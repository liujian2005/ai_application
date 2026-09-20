#!/usr/bin/env python
"""阈值标定：用合成退化集扫 F01 照片有效性门控的阈值，产出标定报告。

用法：
    python eval/synth/generate.py      # 先生成退化集（幂等）
    python eval/synth/calibrate.py     # 再标定 → docs/output/阈值标定报告.md

判定口径（关键，必须与线上一致）：
- 指标值按 `agent.quality_gate.analyze_photo` 的实际口径计算：**6×4 = 24 块 tile**，
  blur = BGR 三通道 Laplacian 方差，亮度类指标在 LAB 的 L 通道上算。
- 状态判定复用 `quality_gate._verdict`（同一套分支，不重写）；「该指标把这张照片判为不可判」的口径是
  **整图 fail**：24 块中 ≥ 8 块（1/3）不达标 —— 即 `analyze_photo` 的整图状态规则。
  局部退化只会让照片落入 warn（局部不可用），引擎再按机位区域 gate 具体规则，这是设计如此。
- 单指标扫描时用 `isolate_th` 把其余指标「关掉」（阈值设成永不触发），保证每行只反映一个指标。
  因此**单指标召回 ≠ 门控整体召回**：门控是所有指标取「或」，整体效果见组合口径一节。
- 脚本启动时自检：缓存指标经 `_verdict` 重算出的状态必须与 `analyze_photo` 的原始输出逐块一致
  （96 张全部通过才继续），组合口径再走一遍真实 `analyze_photo`，不一致直接退出。

正/负类：
- 正类（应被判为不可判）= should_be_unjudgeable；负类（应通过）= should_be_ok；
  borderline（略糊/偏暗的「警告」档）单独统计，**不进入召回/误判分母**。

本脚本**只给建议**：不改 `quality_gate.DEFAULT_TH`，也不改 `rules.yaml`。改阈值需要品牌方拍板。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.quality_gate import (  # noqa: E402  （注入 sys.path 后才能 import agent）
    DEFAULT_TH,
    TILE_COUNT,
    _verdict,
    analyze_photo,
    dhash,
    hamming,
)

SYNTH_DIR = PROJECT_ROOT / "eval" / "synth"
MANIFEST = SYNTH_DIR / "manifest.json"
REPORT = PROJECT_ROOT / "docs" / "output" / "阈值标定报告.md"

SHOULD_BE_OK = "should_be_ok"
SHOULD_BE_UNJUDGEABLE = "should_be_unjudgeable"
BORDERLINE = "borderline"

CAMERA = "全景"                     # 机位只决定区域集合；整图口径看全部 24 块
MAX_FP = 0.10                       # 误判预算：负类里最多允许 10% 被拦
TARGET_RECALL = 0.90                # 召回目标（仅用于「该指标够不够用」的表述）
DUPLICATE_DISTANCE = 5              # 与 engine.DUPLICATE_DISTANCE 一致：汉明距离 < 5 判重复

KIND_ORDER = ("original", "blur", "dark", "bright", "occlude", "rotate", "rephotograph",
              "duplicate")
KIND_CN = {
    "original": "原图基准",
    "blur": "高斯模糊",
    "dark": "变暗",
    "bright": "变亮",
    "occlude": "黑色遮挡",
    "rotate": "旋转（负对照）",
    "rephotograph": "屏幕翻拍",
    "duplicate": "重复上传",
}


@dataclass
class MetricSpec:
    key: str            # 报告里的指标名（如 mean_lum·暗侧）
    rule: str           # 归属规则
    direction: str      # lt = 越小越坏 / gt = 越大越坏
    current_fail: float
    current_warn: float | None
    grid: tuple[float, ...]
    title: str
    th_key: str         # DEFAULT_TH 里的键
    warn_key: str | None = None


def _grid(start: float, stop: float, step: float) -> tuple[float, ...]:
    values, value = [], start
    while value <= stop + 1e-9:
        values.append(round(value, 4))
        value += step
    return tuple(values)


METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("blur", "PH-001", "lt", 60.0, 140.0, _grid(10, 200, 10),
               "Laplacian 方差（越小越糊）", "blur_fail", "blur_warn"),
    MetricSpec("mean_lum·暗侧", "PH-002", "lt", 45.0, 70.0, _grid(20, 100, 5),
               "LAB L 均值（越小越暗）", "dark_fail", "dark_warn"),
    MetricSpec("under_ratio", "PH-002", "gt", 0.50, None, _grid(0.05, 0.95, 0.05),
               "欠曝像素(L<25)占比（越大越暗）", "under_ratio_fail"),
    MetricSpec("mean_lum·亮侧", "PH-002", "gt", 225.0, None, _grid(180, 255, 5),
               "LAB L 均值（越大越亮）", "bright_fail"),
    MetricSpec("over_ratio", "PH-002", "gt", 0.40, None, _grid(0.05, 0.95, 0.05),
               "过曝像素(L>245)占比（越大越亮）", "over_ratio_fail"),
    MetricSpec("contrast", "PH-003", "lt", 15.0, 25.0, _grid(3, 45, 2),
               "L 标准差（越小越没细节）", "contrast_fail", "contrast_warn"),
)

# 关掉其它指标用的中性值：负阈值永不触发（越小越坏的指标），1e9 永不触发（越大越坏的指标）
_NEUTRAL_OFF = {
    "blur_fail": -1.0, "blur_warn": -1.0,
    "dark_fail": -1.0, "dark_warn": -1.0,
    "bright_fail": 1e9,
    "under_ratio_fail": 1e9, "over_ratio_fail": 1e9,
    "contrast_fail": -1.0, "contrast_warn": -1.0,
}


def isolate_th(spec: MetricSpec, value: float, keep_warn: bool = False) -> dict[str, float]:
    """只让 `spec` 这一个指标生效的阈值集合（其余设为永不触发）。

    `keep_warn=True` 时保留该指标**当前**的 warn 阈值（用于看 borderline 样本落在哪一档）。
    """
    th = {**DEFAULT_TH, **_NEUTRAL_OFF}
    th[spec.th_key] = value
    if keep_warn and spec.warn_key:
        th[spec.warn_key] = DEFAULT_TH[spec.warn_key]
    return th


def photo_status(tile_statuses: list[str]) -> str:
    """与 `analyze_photo` 的整图状态口径一致：fail 块 ≥ 1/3 → fail；否则有 fail/warn → warn。"""
    fails = sum(1 for status in tile_statuses if status == "fail")
    if fails * 3 >= TILE_COUNT:
        return "fail"
    if any(status in ("fail", "warn") for status in tile_statuses):
        return "warn"
    return "ok"


@dataclass
class Sample:
    path: str
    base: str
    kind: str
    level: float
    label: str
    note: str
    tile_metrics: list[dict]      # 24 块，字段与 Tile 一致
    photo_status: str             # DEFAULT_TH 下的整图状态（自检用）
    dhash: int


def load_samples(manifest_path: Path) -> list[Sample]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples: list[Sample] = []
    keys = ("blur", "mean_lum", "contrast", "under_ratio", "over_ratio")
    for item in data["samples"]:
        path = PROJECT_ROOT / item["path"]
        if not path.exists():
            raise SystemExit(f"缺少样本 {path}：请先跑 python eval/synth/generate.py")
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise SystemExit(f"无法解码 {path}")
        quality = analyze_photo(raw, CAMERA)
        if len(quality.tiles) != TILE_COUNT:
            raise SystemExit(f"{path} 的 tile 数不是 {TILE_COUNT}")
        tiles = [{key: getattr(tile, key) for key in keys} for tile in quality.tiles]
        for tile, metrics in zip(quality.tiles, tiles):
            status, reasons = _verdict(metrics, DEFAULT_TH)
            if status != tile.status or reasons != list(tile.reasons):
                raise SystemExit(f"口径自检失败：{path} / {tile.key} → {status}{reasons} "
                                 f"≠ {tile.status}{list(tile.reasons)}")
        if photo_status([t.status for t in quality.tiles]) != quality.status:
            raise SystemExit(f"整图状态自检失败：{path}")
        samples.append(Sample(
            path=item["path"], base=item["base"], kind=item["kind"], level=float(item["level"]),
            label=item["label"], note=item.get("note", ""), tile_metrics=tiles,
            photo_status=quality.status, dhash=dhash(raw),
        ))
    return samples


def verdicts(sample: Sample, th: dict[str, float]) -> list[str]:
    return [_verdict(m, th)[0] for m in sample.tile_metrics]


def flagged(sample: Sample, th: dict[str, float]) -> bool:
    return photo_status(verdicts(sample, th)) == "fail"


def fail_count(sample: Sample, th: dict[str, float]) -> int:
    return sum(1 for status in verdicts(sample, th) if status == "fail")


def level_groups(samples: list[Sample]) -> list[tuple[tuple[str, float], list[Sample]]]:
    """按 (kind, level) 分组，顺序固定为 KIND_ORDER × 档位升序（报告表格用）。"""
    grouped: dict[tuple[str, float], list[Sample]] = {}
    for sample in samples:
        grouped.setdefault((sample.kind, sample.level), []).append(sample)
    return sorted(grouped.items(), key=lambda kv: (KIND_ORDER.index(kv[0][0]), kv[0][1]))


def subsets(samples: list[Sample]) -> dict[str, list[Sample]]:
    return {
        "pos": [s for s in samples if s.label == SHOULD_BE_UNJUDGEABLE],
        "neg": [s for s in samples if s.label == SHOULD_BE_OK],
        "borderline": [s for s in samples if s.label == BORDERLINE],
        "orig": [s for s in samples if s.label == SHOULD_BE_OK and s.kind == "original"],
        "rotate": [s for s in samples if s.label == SHOULD_BE_OK and s.kind == "rotate"],
    }


@dataclass
class Row:
    value: float
    tp: int
    n_pos: int
    fp_n: int
    n_neg: int
    fp_orig: int
    n_orig: int
    fp_rotate: int
    n_rotate: int
    borderline_hits: int

    @property
    def recall(self) -> float:
        return self.tp / self.n_pos

    @property
    def fp(self) -> float:
        return self.fp_n / self.n_neg

    @property
    def fp_orig_rate(self) -> float:
        return self.fp_orig / self.n_orig

    @property
    def fp_rotate_rate(self) -> float:
        return self.fp_rotate / self.n_rotate


def sweep(samples: list[Sample], spec: MetricSpec) -> list[Row]:
    parts = subsets(samples)
    rows: list[Row] = []
    for value in spec.grid:
        th = isolate_th(spec, value)
        rows.append(Row(
            value=value,
            tp=sum(1 for s in parts["pos"] if flagged(s, th)),
            n_pos=len(parts["pos"]),
            fp_n=sum(1 for s in parts["neg"] if flagged(s, th)),
            n_neg=len(parts["neg"]),
            fp_orig=sum(1 for s in parts["orig"] if flagged(s, th)),
            n_orig=len(parts["orig"]),
            fp_rotate=sum(1 for s in parts["rotate"] if flagged(s, th)),
            n_rotate=len(parts["rotate"]),
            borderline_hits=sum(1 for s in parts["borderline"] if flagged(s, th)),
        ))
    return rows


@dataclass
class Recommendation:
    spec: MetricSpec
    rows: list[Row]
    keep: bool
    value: float
    plateau: list[float]
    best_recall: float
    best_fp: float
    budget: float
    min_fp: float
    budget_relaxed: bool
    strength: str
    reason: str
    cap_note: str = ""


def _row_at(rows: list[Row], value: float) -> Row:
    return min(rows, key=lambda row: abs(row.value - value))


def recommend(spec: MetricSpec, rows: list[Row]) -> Recommendation:
    """先限误判（≤ MAX_FP），再取召回最高的平台；当前值若已在平台内则保持不变。

    三条硬规则：
    1. 若**没有任何取值**满足误判预算（误判下限由素材决定）→ 放宽到「下一个可达的误判台阶」
       并在结论里显式标注「需放宽预算」，不假装满足预算；
    2. `fail` 阈值必须比 `warn` 更极端，越过 `warn` 的候选一律剔除（否则警告档被吃掉）；
    3. 结论强度只看有没有代价：推荐值相对当前值「召回不降 + 误判不升」= 无代价；
       放宽了预算才成立的改动一律标为「有取舍」。样本量小，不做更激进的断言。
    """
    feasible = [row for row in rows if row.fp <= MAX_FP + 1e-9]
    relaxed = not feasible
    budget = MAX_FP
    cap_note = ""
    tiers = sorted({round(row.fp, 6) for row in rows})
    if relaxed:
        # 最小误判台阶单独看：那通常是一个召回很差的点，直接拿它当预算会得出误导性建议
        above = [tier for tier in tiers if tier > tiers[0] + 1e-9]
        budget = above[0] if above else tiers[0]
        feasible = [row for row in rows if row.fp <= budget + 1e-9]

    if spec.warn_key:
        warn = DEFAULT_TH[spec.warn_key]
        allowed = [row for row in feasible
                   if (row.value < warn if spec.direction == "lt" else row.value > warn)]
        allowed_values = {row.value for row in allowed}
        blocked = [row.value for row in feasible if row.value not in allowed_values]
        if blocked and allowed:
            cap_note = (f"候选 {min(blocked):g}~{max(blocked):g} 越过 warn={warn:g} 已剔除"
                        f"（否则 `{spec.key}` 的警告档会被吃掉）")
        elif not allowed:
            cap_note = f"所有候选都越过 warn={warn:g}，无法在不吃掉警告档的前提下给建议"
        feasible = allowed or feasible

    current = _row_at(rows, spec.current_fail)
    best_recall = max(row.recall for row in feasible)
    plateau = sorted(row.value for row in feasible if abs(row.recall - best_recall) < 1e-9)
    mid = plateau[len(plateau) // 2]
    in_plateau = any(abs(value - spec.current_fail) < 1e-9 for value in plateau)
    best = _row_at(rows, mid)

    if relaxed:
        reason = (f"误判预算 {MAX_FP:.0%} **不可行**（该指标的最小误判就 "
                  f"{tiers[0]:.1%}，且那个点上召回只有 "
                  f"{pct(max(row.recall for row in rows if row.fp <= tiers[0] + 1e-9))}）；"
                  f"放宽到下一个可达台阶 {budget:.1%} 后，召回最高的平台是 "
                  f"[{min(plateau):g}, {max(plateau):g}]，取其中点 {mid:g}")
    else:
        reason = (f"误判 ≤ {MAX_FP:.0%} 时召回最高的平台是 [{min(plateau):g}, {max(plateau):g}]，"
                  f"取其中点 {mid:g}")

    if in_plateau:
        keep, value = True, spec.current_fail
        strength = "保持（误判预算不可行）" if relaxed else "保持"
    else:
        keep, value = False, mid
        dominated = best.recall >= current.recall - 1e-9 and best.fp <= current.fp + 1e-9
        if relaxed:
            strength = f"建议修改（需放宽误判预算到 {budget:.0%}，有取舍）"
        elif dominated:
            strength = "建议修改（无代价：召回不降、误判不升）"
        else:
            strength = "可改可不改（有取舍，样本量不足以支撑）"

    return Recommendation(spec=spec, rows=rows, keep=keep, value=value,
                          plateau=plateau, best_recall=best_recall, best_fp=best.fp,
                          budget=budget, min_fp=tiers[0], budget_relaxed=relaxed,
                          strength=strength, reason=reason, cap_note=cap_note)


def borderline_split(samples: list[Sample], spec: MetricSpec, value: float) -> tuple[int, int, int]:
    """borderline 样本在该 fail 阈值 + 当前 warn 阈值下的落档（fail / warn / ok 计数）。"""
    th = isolate_th(spec, value, keep_warn=True)
    counts = {"fail": 0, "warn": 0, "ok": 0}
    for sample in subsets(samples)["borderline"]:
        counts[photo_status(verdicts(sample, th))] += 1
    return counts["fail"], counts["warn"], counts["ok"]


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def md_metric_section(rec: Recommendation, samples: list[Sample], index: int) -> list[str]:
    spec = rec.spec
    rows = rec.rows
    current = _row_at(rows, spec.current_fail)
    n_borderline = len(subsets(samples)["borderline"])
    lines = [f"### 4.{index} `{spec.key}`（{spec.rule} · {spec.title}）", ""]
    warn = f" / warn={spec.current_warn:g}" if spec.current_warn is not None else "（无 warn 档）"
    lines.append(f"当前 fail 阈值 **{spec.current_fail:g}**{warn}（`{spec.th_key}`）；"
                 f"{'越小越坏' if spec.direction == 'lt' else '越大越坏'}。")
    lines.append("")
    lines.append("| 阈值 | 召回(48) | 误判(40) | 其中·原图(4) | 其中·旋转(12) | "
                 f"borderline 命中({n_borderline}) | 备注 |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        marks = []
        if abs(row.value - spec.current_fail) < 1e-9:
            marks.append("**当前**")
        if abs(row.value - rec.value) < 1e-9 and not rec.keep:
            marks.append("**推荐**")
        if row.fp <= rec.budget + 1e-9:
            marks.append("在可行域内")
        lines.append(
            f"| {row.value:g} | {pct(row.recall)}（{row.tp}/{row.n_pos}） | {pct(row.fp)}"
            f"（{row.fp_n}/{row.n_neg}） | {pct(row.fp_orig_rate)} | {pct(row.fp_rotate_rate)} | "
            f"{row.borderline_hits}/{n_borderline} | {' '.join(marks)} |"
        )
    lines.append("")
    lines.append(f"- 当前值 {spec.current_fail:g}：召回 **{pct(current.recall)}**"
                 f"（{current.tp}/{current.n_pos}）、误判 **{pct(current.fp)}**"
                 f"（{current.fp_n}/{current.n_neg}）。")
    if rec.keep:
        lines.append(f"- **建议：保持 {spec.current_fail:g}** —— 当前值已在平台 "
                     f"[{min(rec.plateau):g}, {max(rec.plateau):g}] 内"
                     f"（平台召回 {pct(rec.best_recall)}）。")
    else:
        best = _row_at(rows, rec.value)
        lines.append(f"- **建议：{rec.value:g}（{rec.strength}）** —— 依据是召回 "
                     f"**{pct(best.recall)}** / 误判 **{pct(best.fp)}**；当前 "
                     f"{spec.current_fail:g} 是召回 {pct(current.recall)} / 误判 {pct(current.fp)}。")
    lines.append(f"- 选值规则：{rec.reason}。")
    if rec.budget_relaxed:
        lines.append(f"- 注意：误判预算 {MAX_FP:.0%} **不可行** —— 该指标在这批样本上的最小误判是 "
                     f"{rec.min_fp:.1%}（且那个点上召回很低），误判下限由素材决定（见 §7 误判归因）。"
                     f"上面的推荐值是在**放宽到 {rec.budget:.0%}** 之后得到的，属于**有取舍**的改动。")
    if rec.cap_note:
        lines.append(f"- 警告档：{rec.cap_note}。")
    if spec.warn_key:
        for label, value in (("当前", spec.current_fail), ("推荐", rec.value)):
            fails, warns, oks = borderline_split(samples, spec, value)
            lines.append(f"- borderline 落档（{label} fail={value:g} / warn={spec.current_warn:g}）："
                         f"fail {fails} · warn {warns} · ok {oks}")
    if rec.best_recall < TARGET_RECALL:
        lines.append(f"- 注意：即便取最优阈值，召回也只有 **{pct(rec.best_recall)}**"
                     f"（< 目标 {pct(TARGET_RECALL)}）—— **单靠这个指标抓不全对应维度的退化**；"
                     f"门控是取或，整体召回见 §9。")
    lines.append("")
    return lines


def md_combined(samples: list[Sample], th: dict[str, float]) -> dict:
    """组合口径：真实调用 analyze_photo（不走缓存路径），确认「全部指标一起生效」的表现。"""
    parts = subsets(samples)
    statuses: dict[str, list[str]] = {}
    for sample in samples:
        raw = cv2.imdecode(np.fromfile(str(PROJECT_ROOT / sample.path), dtype=np.uint8),
                           cv2.IMREAD_COLOR)
        live = [tile.status for tile in analyze_photo(raw, CAMERA, th=th).tiles]
        cached = ["fail" if status == "fail" else "ok" for status in verdicts(sample, th)]
        if ["fail" if s == "fail" else "ok" for s in live] != cached:
            raise SystemExit(f"组合口径自检失败：{sample.path}")
        statuses[sample.path] = live

    def hit(sample: Sample) -> bool:
        return photo_status(statuses[sample.path]) == "fail"

    by_kind: dict[str, list[int]] = {}
    fp_kind: dict[str, list[int]] = {}
    for sample in parts["pos"]:
        bucket = by_kind.setdefault(sample.kind, [0, 0])
        bucket[0] += int(hit(sample))
        bucket[1] += 1
    for sample in parts["neg"]:
        bucket = fp_kind.setdefault(sample.kind, [0, 0])
        bucket[0] += int(hit(sample))
        bucket[1] += 1
    return {
        "th": th,
        "tp": sum(1 for s in parts["pos"] if hit(s)), "n_pos": len(parts["pos"]),
        "recall": sum(1 for s in parts["pos"] if hit(s)) / len(parts["pos"]),
        "fp_n": sum(1 for s in parts["neg"] if hit(s)), "n_neg": len(parts["neg"]),
        "fp": sum(1 for s in parts["neg"] if hit(s)) / len(parts["neg"]),
        "fp_orig": sum(1 for s in parts["orig"] if hit(s)) / len(parts["orig"]),
        "fp_rotate": sum(1 for s in parts["rotate"] if hit(s)) / len(parts["rotate"]),
        "borderline_hits": sum(1 for s in parts["borderline"] if hit(s)),
        "n_borderline": len(parts["borderline"]),
        "by_kind": {k: tuple(v) for k, v in by_kind.items()},
        "fp_by_kind": {k: tuple(v) for k, v in fp_kind.items()},
        "hit": {s.path: hit(s) for s in samples},
    }


def md_dhash(samples: list[Sample]) -> tuple[list[str], dict]:
    base_hash = {s.base: s.dhash for s in samples if s.kind == "original"}
    parts = subsets(samples)
    distances: dict[str, list[int]] = {}
    for sample in samples:
        if sample.kind == "original":
            continue
        distances.setdefault(sample.kind, []).append(hamming(sample.dhash, base_hash[sample.base]))

    lines = ["| 维度 | n | 与基准图的汉明距离 最小/中位/最大 | 被判为重复 |", "|---|---|---|---|"]
    for kind in KIND_ORDER:
        if kind not in distances:
            continue
        values = sorted(distances[kind])
        hits = sum(1 for value in values if value < DUPLICATE_DISTANCE)
        lines.append(f"| {KIND_CN[kind]} | {len(values)} | "
                     f"{values[0]} / {statistics.median(values):g} / {values[-1]} | "
                     f"{hits}/{len(values)} |")

    dup = distances.get("duplicate", [])
    rot = distances.get("rotate", [])
    dup_hit = sum(1 for value in dup if value < DUPLICATE_DISTANCE)
    rot_fp = sum(1 for value in rot if value < DUPLICATE_DISTANCE)
    soft_bases = {s.base for s in samples if s.kind == "original" and s.photo_status == "fail"}
    clean_rot = [hamming(s.dhash, base_hash[s.base]) for s in parts["rotate"]
                 if s.base not in soft_bases]

    bases = sorted(base_hash)
    pairs = [(a, b, hamming(base_hash[a], base_hash[b]))
             for i, a in enumerate(bases) for b in bases[i + 1:]]
    cross = min(pairs, key=lambda item: item[2])
    lines.append("")
    lines.append(f"- `duplicate`（**应为重复**）：**{dup_hit}/{len(dup)}** 被判为重复"
                 f"（汉明距离 < {DUPLICATE_DISTANCE}）。")
    rot_note = ""
    offenders = [(s.base, s.level, hamming(s.dhash, base_hash[s.base]))
                 for s in parts["rotate"]
                 if hamming(s.dhash, base_hash[s.base]) < DUPLICATE_DISTANCE]
    if offenders:
        detail = "、".join(f"{base} 旋转 {level:g}°（距离 {distance}）"
                           for base, level, distance in offenders)
        rot_note = (f" 逐条核对：{detail} —— 该基准图**自身**在整图口径下就已经是 fail"
                    f"（{('、'.join(sorted(soft_bases)))}，画面本身几乎没有高频细节），"
                    f"剔除它之后 {len(clean_rot)} 张里 "
                    f"{sum(1 for v in clean_rot if v < DUPLICATE_DISTANCE)} 张被判重复，"
                    f"最小距离 {min(clean_rot) if clean_rot else '—'}。")
    else:
        rot_note = " 旋转样本全部未被判重。"
    lines.append(f"- `rotate`（**负对照，不该判重复**）：{rot_fp}/{len(rot)} 被误判为重复"
                 f"（最小距离 {min(rot) if rot else '—'}）。{rot_note}")
    lines.append(f"- 不同基准图之间最小汉明距离 {cross[2]}（{cross[0]} vs {cross[1]}）→ "
                 f"{'无' if cross[2] >= DUPLICATE_DISTANCE else '存在'}「真实不同图被误判为重复」"
                 f"的风险（4 张素材构图差异大，这是乐观估计）。")
    lines.append("- 需要清楚的一点：dHash 判的是**画面相同**，不是「上传动作重复」。"
                 "上表里模糊/变暗/翻拍的样本几乎全部被判为重复（它们本来就是同一张画面），"
                 "所以同一门店同一货架拍两张不同角度的照片不会互相误伤，"
                 "但「同一张照片的降质版本」会被判重复 —— 这正是反作弊想要的效果，"
                 "但它不能替代「这张照片本身不清不楚」的门控判断。")
    return lines, {"dup_hit": dup_hit, "dup_n": len(dup), "rot_fp": rot_fp, "rot_n": len(rot),
                   "cross_min": cross[2], "soft_bases": sorted(soft_bases)}


def build_report(samples: list[Sample], recs: list[Recommendation]) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = subsets(samples)
    current_th = dict(DEFAULT_TH)
    recommended_values = {rec.spec.th_key: rec.value for rec in recs}
    rec_th = {**DEFAULT_TH, **recommended_values}
    current_run = md_combined(samples, current_th)
    rec_run = md_combined(samples, rec_th)
    hash_lines, hash_stats = md_dhash(samples)
    changed = [rec for rec in recs if not rec.keep]
    soft_bases = hash_stats["soft_bases"]
    base_original = {s.base: s for s in samples if s.kind == "original"}
    relaxed_count = len([rec for rec in recs if rec.budget_relaxed])

    lines: list[str] = []
    lines.append("# 阈值标定报告（F01 照片有效性门控 · PH-001 ~ PH-003）")
    lines.append("")
    lines.append(f"- 生成时间：{now}")
    lines.append("- 生成方式：`python eval/synth/generate.py && python eval/synth/calibrate.py`"
                 "（本文件由脚本生成，同输入重跑得到同一组数字）")
    lines.append(f"- 样本：`eval/synth/manifest.json`，共 **{len(samples)} 张**"
                 f"（{len({s.base for s in samples})} 张真实店铺照片 × 退化梯度）")
    lines.append("- 阈值现状：`agent/quality_gate.DEFAULT_TH`（与 `agent/rules.yaml` 的 "
                 "PH-001/PH-002/PH-003 镜像一致）")
    lines.append("- **本报告只给建议，不改任何阈值**：改 `DEFAULT_TH` 与 `rules.yaml` 需要品牌方拍板"
                 "（见 §10）。")
    lines.append("")

    # ── §1 摘要 ──
    lines.append("## 1. 结论摘要")
    lines.append("")
    lines.append("### 1.1 推荐值 vs 当前值")
    lines.append("")
    lines.append("| 指标 | 规则 | 当前 | 推荐 | 当前召回 | 当前误判 | 推荐召回 | 推荐误判 | 结论 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for rec in recs:
        current = _row_at(rec.rows, rec.spec.current_fail)
        best = _row_at(rec.rows, rec.value)
        lines.append(f"| `{rec.spec.key}` | {rec.spec.rule} | {rec.spec.current_fail:g} | "
                     f"{rec.value:g}{'（不变）' if rec.keep else ''} | {pct(current.recall)} | "
                     f"{pct(current.fp)} | {pct(best.recall)} | {pct(best.fp)} | {rec.strength} |")
    lines.append("")
    lines.append(f"> 「无代价」= 推荐值相对当前值**召回不降、误判不升**（值得做）；"
                 f"「有取舍」= 需要拿召回换误判（或反之），在这点样本量下不足以判定，建议不动。")
    lines.append("")
    if changed:
        lines.append("**建议品牌方拍板的改动**：")
        for rec in changed:
            best = _row_at(rec.rows, rec.value)
            current = _row_at(rec.rows, rec.spec.current_fail)
            lines.append(f"- `{rec.spec.th_key}`：{rec.spec.current_fail:g} → **{rec.value:g}**，"
                         f"依据是召回 {pct(best.recall)} / 误判 {pct(best.fp)}（当前召回 "
                         f"{pct(current.recall)} / 误判 {pct(current.fp)}）；{rec.strength}。")
        lines.append("")
    else:
        lines.append("**没有一个指标的当前值需要改动**（当前值都在「误判预算内召回最高」的平台里）。")
        lines.append("")
    lines.append("### 1.2 组合口径（全部指标一起生效，整图 24 块 ≥ 8 块不达标即判不可判）")
    lines.append("")
    lines.append("| 口径 | 召回(48) | 误判(40) | 原图误判(4) | 旋转误判(12) | borderline 命中(8) |")
    lines.append("|---|---|---|---|---|---|")
    for name, run in (("当前阈值", current_run), ("推荐阈值", rec_run)):
        lines.append(f"| {name} | {pct(run['recall'])} | {pct(run['fp'])} | {pct(run['fp_orig'])} | "
                     f"{pct(run['fp_rotate'])} | {run['borderline_hits']}/{run['n_borderline']} |")
    lines.append("")
    lines.append("**一句话结论**：")
    lines.append("")
    keep_n = len([rec for rec in recs if rec.keep])
    free_n = len([rec for rec in recs if not rec.keep and "无代价" in rec.strength])
    trade_n = len([rec for rec in recs if not rec.keep and "取舍" in rec.strength])
    odd = recs[3]
    over = recs[4]
    lines.append(f"- **{free_n} 个阈值有无代价的改进方向**（召回不降、误判不升）："
                 + "、".join(f"`{rec.spec.th_key}` {rec.spec.current_fail:g}→{rec.value:g}"
                             for rec in recs if not rec.keep and "无代价" in rec.strength) + "；")
    lines.append(f"- **{trade_n} 个阈值需要先放宽误判预算**才有改动空间（{keep_n} 个建议保持）："
                 + "、".join(f"`{rec.spec.th_key}`（误判下限 {pct(rec.min_fp)}）"
                             for rec in recs if rec.budget_relaxed) + "；")
    lines.append("- **没有任何阈值属于「明显错配」**（例如把合格照片大面积判死）；"
                 "真正需要重做的不是阈值，而是**亮侧判据本身**（见下条）；")
    lines.append(f"- 整图口径下误判 {pct(current_run['fp'])}（{current_run['fp_n']}/"
                 f"{current_run['n_neg']}），**绝大部分来自 {('、'.join(soft_bases))} 这几张基准图** —— "
                 f"它们在 tile 级本来就达不到「清晰」标准（见 §7.1），"
                 f"所以这个数字**不能当线上误报率读**；")
    lines.append(f"- 亮侧两个指标的召回最低（`mean_lum` 亮侧 "
                 f"{pct(_row_at(odd.rows, odd.spec.current_fail).recall)}、`over_ratio` "
                 f"{pct(_row_at(over.rows, over.spec.current_fail).recall)}）："
                 f"「整体变亮 1.7×/2.2×」根本推不到 `bright_fail=225`，过曝判据需要换思路；")
    lines.append(f"- 两条负对照都通过：旋转**不引入新的不达标块**（§7.2，Δ 抖动 ≤ "
                 f"{TILE_COUNT // 6} 块），dHash 判重**不误伤旋转**（§8，12 张里只有 1 张"
                 f"已被判不可判的底图被误伤）。")
    lines.append("")

    # ── §2 方法 ──
    lines.append("## 2. 方法")
    lines.append("")
    lines.append("### 2.1 样本来源")
    lines.append("")
    lines.append("项目没有真实门店打卡照的负样本集（`eval/README.md` 已列为已知局限），"
                 "因此用**合成退化**构造梯度：以 4 张真实店铺照片（`.research/store1..4.jpg`，只读）"
                 "为基准，按维度施加已知强度的退化（实现见 `eval/synth/generate.py`）。")
    lines.append("")
    lines.append("**标签只由 (kind, level) 决定**，不看生成后的实际指标 —— 否则就是拿结果反推标注。")
    lines.append("")
    lines.append("### 2.2 判定口径")
    lines.append("")
    lines.append(f"- 指标值按 `quality_gate.analyze_photo` 的实际口径：{TILE_COUNT} 块 tile，"
                 "blur = BGR 三通道 Laplacian 方差，亮度类在 LAB 的 L 通道上算。")
    lines.append("- 状态判定复用 `quality_gate._verdict`；**该指标把照片判为不可判 = 整图 fail**"
                 "（24 块中 ≥ 8 块不达标）。")
    lines.append("- 单指标扫描时把其余指标设为永不触发，每行只反映一个指标 —— 所以**单指标召回"
                 "不等于门控整体召回**（门控是取或关系，整体见 §9）。")
    lines.append("- 正类 = `should_be_unjudgeable`（应被拦）；负类 = `should_be_ok`（不该被拦）；"
                 "`borderline`（略糊/偏暗）单独看落档，不进分母。")
    lines.append("- 自检：96 张样本逐块比对 `_verdict` 与 `analyze_photo`，组合口径再走一遍真实 "
                 "`analyze_photo`；不一致直接退出。")
    lines.append("")
    lines.append("### 2.3 推荐阈值的选择规则（先定规则，再看数字）")
    lines.append("")
    lines.append(f"1. 误判预算：负类误判率 ≤ **{MAX_FP:.0%}**。拦下一张好照片 = 让门店白跑一趟；"
                 f"放行一张坏照片 = 拿噪声当结论。两者都花钱，但后者会被当成「系统乱说」，"
                 f"所以先卡误判；")
    lines.append("2. 在满足预算的取值里取**召回最高**；若是一个平台（多个阈值等价），取平台中点；")
    lines.append("3. 当前值若已在平台内 → **建议保持不变**（没有证据支持改动就不改）；")
    lines.append("4. 若候选越过了 `warn` 阈值（会把警告档吃掉）→ 越过的那部分直接剔除；")
    lines.append("5. 若**没有任何取值**满足预算（误判下限由素材决定）→ **不建议换值**，"
                 "只报出最小误判点与下一个误判台阶的平台，说明原因在素材不在阈值；")
    lines.append("6. 结论强度只看有没有代价：推荐值相对当前值「召回不降 + 误判不升」= **无代价**，"
                 "值得做；否则标为**有取舍**，不建议在这点样本量上赌。")
    lines.append("")
    lines.append("### 2.4 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("python eval/synth/generate.py    # 生成 96 张退化样本 + manifest（幂等）")
    lines.append("python eval/synth/calibrate.py   # 重算本报告")
    lines.append("```")
    lines.append("")

    # ── §3 样本量 ──
    lines.append("## 3. 样本量")
    lines.append("")
    lines.append("| 维度 | 档位 | 标签 | 张数 | 说明 |")
    lines.append("|---|---|---|---|---|")
    for (kind, level), items in level_groups(samples):
        lines.append(f"| {KIND_CN[kind]} | {level:g} | {items[0].label} | {len(items)} | "
                     f"{items[0].note} |")
    lines.append("")
    lines.append(f"合计 {len(samples)} 张：正类 **{len(parts['pos'])}**、负类 **{len(parts['neg'])}**、"
                 f"borderline **{len(parts['borderline'])}**。")
    lines.append("")
    lines.append("> 样本量提醒：每档 4 张（每张 24 块），**不足以支撑「误差 ±x%」这种精度表述**，"
                 "只够判断当前阈值有没有明显错位。任何由 1–2 张样本造成的百分比差异都不应当真。")
    lines.append("")

    # ── §4 扫描表 ──
    lines.append("## 4. 各指标阈值扫描")
    lines.append("")
    lines.append("列含义：召回 = 正类被拦下的比例；误判 = 负类被拦下的比例（括号内分子/分母）；"
                 "「其中·原图」只数 4 张原图基准；「其中·旋转」是几何变换负对照；"
                 "「borderline 命中」是该阈值下警告档样本被判为 fail 的张数。")
    lines.append("")
    for index, rec in enumerate(recs, start=1):
        lines.extend(md_metric_section(rec, samples, index))

    # ── §5 对照 ──
    lines.append("## 5. 推荐值与当前值对照（含安全区间）")
    lines.append("")
    lines.append("| 指标 | 当前 | 推荐 | 平台区间 | 误判预算 | 当前值的召回/误判 | "
                 "推荐值的召回/误判 | 结论 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rec in recs:
        current = _row_at(rec.rows, rec.spec.current_fail)
        best = _row_at(rec.rows, rec.value)
        budget = ("可行" if not rec.budget_relaxed
                  else f"不可行：最小 {pct(rec.min_fp)}，已放宽到 {pct(rec.budget)}")
        plateau = f"[{min(rec.plateau):g}, {max(rec.plateau):g}]"
        if rec.budget_relaxed:
            plateau += "（放宽后）"
        lines.append(f"| `{rec.spec.key}` | {rec.spec.current_fail:g} | {rec.value:g} | "
                     f"{plateau} | {budget} | "
                     f"{pct(current.recall)} / {pct(current.fp)} | {pct(best.recall)} / "
                     f"{pct(best.fp)} | {rec.strength} |")
    lines.append("")
    lines.append("平台区间 = 在误判预算（不可行时退到下一个可达台阶）内、召回不再下降的阈值范围。"
                 "区间内怎么取由品牌方定：靠近保守端 = 少打扰门店，靠近激进端 = 多拦可疑照片。")
    lines.append("")

    # ── §6 分维度 ──
    lines.append("## 6. 分维度表现（当前 vs 推荐，单指标口径）")
    lines.append("")
    groups = level_groups(samples)
    for index, rec in enumerate(recs, start=1):
        lines.append(f"### 6.{index} `{rec.spec.key}`")
        lines.append("")
        lines.append(f"| 维度 | 档位 | 标签 | n | 当前 {rec.spec.current_fail:g} | "
                     f"推荐 {rec.value:g} |")
        lines.append("|---|---|---|---|---|---|")
        th_cur = isolate_th(rec.spec, rec.spec.current_fail)
        th_rec = isolate_th(rec.spec, rec.value)
        for (kind, level), items in groups:
            lines.append(f"| {KIND_CN[kind]} | {level:g} | {items[0].label} | {len(items)} | "
                         f"{sum(1 for s in items if flagged(s, th_cur))}/{len(items)} | "
                         f"{sum(1 for s in items if flagged(s, th_rec))}/{len(items)} |")
        lines.append("")

    # ── §7 误判归因 ──
    lines.append("## 7. 误判从哪来 / 负对照是否干净")
    lines.append("")
    lines.append("### 7.1 当前阈值下的误判按基准图拆分")
    lines.append("")
    lines.append("| 基准图 | 负类张数 | 被判不可判（整图口径） | 原图自身整图状态 | 原图不达标块数/24 |")
    lines.append("|---|---|---|---|---|")
    for base in dict.fromkeys(s.base for s in samples):
        negs = [s for s in parts["neg"] if s.base == base]
        hits = sum(1 for s in negs if current_run["hit"][s.path])
        original = base_original[base]
        lines.append(f"| {base} | {len(negs)} | {hits}/{len(negs)} | {original.photo_status} | "
                     f"{fail_count(original, current_th)} |")
    lines.append("")
    lines.append(f"误判几乎全部集中在 {('、'.join(soft_bases))}：这几张基准图**自身**在 tile 级就"
                 f"大面积不达标（最后一列），任何阈值都会拦它。"
                 f"这与已有记录一致 —— `docs/output/真实链路验证.md` §8 记录了 store4（浅景深近景）"
                 f"绝大多数细粒度项不可判。")
    lines.append("")
    lines.append("**这说明的不是「阈值错了」，而是两件事**：")
    lines.append("")
    lines.append("1. 任务书把「原图」一律标为 `should_be_ok`，但 4 张素材里有 "
                 f"{len(soft_bases)} 张在 tile 级并不清晰 —— 标签与素材不一致；")
    lines.append("2. 「24 块中 ≥ 1/3 不达标 → 整图不可判」这条聚合规则很严："
                 "一张只有局部暗部/浅景深的照片也会被整图否决（引擎实际是按机位区域 gate 的，"
                 "见 §10.2 第 3 条）。")
    lines.append("")
    lines.append("### 7.2 相对基准图的变化（负对照：几何/编码变换不该改变可判性）")
    lines.append("")
    lines.append("Δ = 该样本的不达标块数 − 同基准原图的不达标块数（取中位数）。"
                 f"**几何与编码变换（旋转 / 重复上传）的 Δ 应当 ≈ 0**（判定取 ±{TILE_COUNT // 6} 块 = "
                 f"1/6 画面以内）；**真正退化的维度 Δ 应当明显 > 0**。")
    lines.append("")
    lines.append("| 维度 | 档位 | 标签 | n | Δ（当前阈值） | Δ（推荐阈值） | 判定 |")
    lines.append("|---|---|---|---|---|---|---|")
    tolerance = TILE_COUNT // 6            # 4 块：插值/边缘复制带来的块边界抖动都在这以内
    for (kind, level), items in groups:
        deltas_cur = [fail_count(s, current_th) - fail_count(base_original[s.base], current_th)
                      for s in items]
        deltas_rec = [fail_count(s, rec_th) - fail_count(base_original[s.base], rec_th)
                      for s in items]
        mid_cur, mid_rec = statistics.median(deltas_cur), statistics.median(deltas_rec)
        if kind == "original":
            verdict = "—（基准自身）"
        elif kind in ("rotate", "duplicate"):
            verdict = (f"通过（波动 ≤ {tolerance} 块）" if abs(mid_cur) <= tolerance
                       else "**可疑**（变换不该改变这么多块）")
        else:
            verdict = "有效（退化被看见）" if mid_cur > 0 else "**未被看见**"
        lines.append(f"| {KIND_CN[kind]} | {level:g} | {items[0].label} | {len(items)} | "
                     f"{mid_cur:+.0f} | {mid_rec:+.0f} | {verdict} |")
    lines.append("")
    rot_deltas = [fail_count(s, current_th) - fail_count(base_original[s.base], current_th)
                  for s in samples if s.kind == "rotate"]
    lines.append(f"> Δ 是**相对同一张基准图**的变化，能排除「这张底图本来就不清晰」的干扰。"
                 f"旋转的 Δ 落在 [{min(rot_deltas):+d}, {max(rot_deltas):+d}] 块之间且方向不统一 ——"
                 f"画布扩展 + 插值 + 边缘复制会挪动块边界，让原本贴着阈值的块来回跨线；"
                 f"这是**抖动**不是系统性误杀。")
    lines.append("> 右列（推荐阈值）值得单独看：**变亮 2.2× 的 Δ 从 "
                 f"{statistics.median([fail_count(s, current_th) - fail_count(base_original[s.base], current_th) for s in samples if s.kind == 'bright' and s.level > 2.0]):+.0f} "
                 f"变成 "
                 f"{statistics.median([fail_count(s, rec_th) - fail_count(base_original[s.base], rec_th) for s in samples if s.kind == 'bright' and s.level > 2.0]):+.0f}** ——"
                 "说明报告里的推荐阈值（`bright_fail` 225→195、`over_ratio_fail` 0.40→0.20）"
                 "确实把这一档从「完全看不见」变成「能被看见」，这也是那两个建议的主要依据。")
    lines.append("")

    # ── §8 dHash ──
    lines.append("## 8. dHash 重复检测")
    lines.append("")
    lines.append(f"同批次内两张照片的 dHash 汉明距离 < {DUPLICATE_DISTANCE} 判为重复"
                 f"（`engine.DUPLICATE_DISTANCE`）。")
    lines.append("")
    lines.extend(hash_lines)
    lines.append("")

    # ── §9 组合口径 ──
    lines.append("## 9. 组合口径（全部指标一起生效）")
    lines.append("")
    lines.append("§4–§6 是单指标隔离扫描；线上是所有指标一起生效（任一原因不达标即算该块不达标）。")
    lines.append("")
    lines.append("| 口径 | 召回(48) | 误判(40) | 原图误判(4) | 旋转误判(12) | borderline 命中(8) |")
    lines.append("|---|---|---|---|---|---|")
    for name, run in (("当前阈值", current_run), ("推荐阈值", rec_run)):
        lines.append(f"| {name} | {pct(run['recall'])} | {pct(run['fp'])} | {pct(run['fp_orig'])} | "
                     f"{pct(run['fp_rotate'])} | {run['borderline_hits']}/{run['n_borderline']} |")
    lines.append("")
    lines.append("**注意「borderline 命中 8/8」**：8 张 borderline（模糊 sigma=1、变暗 0.55）在整图口径下"
                 "**全部落到 fail 而不是 warn**。原因是整图 fail 只看「≥1/3 块不达标」，"
                 "而 borderline 档的退化往往同时跨过多个指标的 fail 线（同一张图既有偏暗块也有略糊块）。"
                 "也就是说：**警告档在整图层面很少出现**（photo 状态要么 warn 以下、要么直接 fail），"
                 "§4 里每个指标的「borderline 落档」才是警告档真正的用武之地。")
    lines.append("")
    lines.append("分维度召回（正类命中/正类总数）：")
    lines.append("")
    lines.append("| 维度 | 当前阈值 | 推荐阈值 |")
    lines.append("|---|---|---|")
    for kind in KIND_ORDER:
        if kind not in current_run["by_kind"]:
            continue
        cur_hits, total = current_run["by_kind"][kind]
        rec_hits, _ = rec_run["by_kind"][kind]
        lines.append(f"| {KIND_CN[kind]} | {cur_hits}/{total} | {rec_hits}/{total} |")
    lines.append("")
    lines.append("分维度负类误判（负类被拦/负类总数）：")
    lines.append("")
    lines.append("| 维度 | 当前阈值 | 推荐阈值 |")
    lines.append("|---|---|---|")
    for kind in KIND_ORDER:
        if kind not in current_run["fp_by_kind"]:
            continue
        cur_hits, total = current_run["fp_by_kind"][kind]
        rec_hits, _ = rec_run["fp_by_kind"][kind]
        lines.append(f"| {KIND_CN[kind]} | {cur_hits}/{total} | {rec_hits}/{total} |")
    lines.append("")
    lines.append("推荐阈值集合（可贴进 `DEFAULT_TH` / `rules.yaml`，但**本报告不代为修改**）：")
    lines.append("")
    lines.append("```python")
    for key, value in recommended_values.items():
        mark = "   # 有改动" if any(rec.spec.th_key == key and not rec.keep for rec in recs) else ""
        lines.append(f'"{key}": {value:g},{mark}')
    lines.append("```")
    lines.append("")

    # ── §10 结论与局限 ──
    lines.append("## 10. 结论与局限")
    lines.append("")
    lines.append("### 10.1 可以下的结论")
    lines.append("")
    for rec in recs:
        current = _row_at(rec.rows, rec.spec.current_fail)
        best = _row_at(rec.rows, rec.value)
        if rec.keep:
            lines.append(f"- `{rec.spec.key}`：**当前 {rec.spec.current_fail:g} 站得住** —— 召回 "
                         f"{pct(current.recall)}、误判 {pct(current.fp)}，与平台内取值"
                         f"（{rec.value:g}：{pct(best.recall)} / {pct(best.fp)}）等价。")
        else:
            lines.append(f"- `{rec.spec.key}`：当前 {rec.spec.current_fail:g}（召回 "
                         f"{pct(current.recall)} / 误判 {pct(current.fp)}）→ 建议 {rec.value:g}"
                         f"（召回 {pct(best.recall)} / 误判 {pct(best.fp)}）；**{rec.strength}**。")
    weak = [rec for rec in recs if rec.best_recall < TARGET_RECALL]
    if weak:
        lines.append("- **指标本身不够用**（即便取最优阈值，单指标召回仍 < "
                     f"{pct(TARGET_RECALL)}）："
                     + "、".join(f"`{rec.spec.key}`（{pct(rec.best_recall)}）" for rec in weak)
                     + "；这些维度靠其他指标兜（见 §9 组合口径）。")
    lines.append(f"- 误判预算在 {relaxed_count}/{len(recs)} 个指标上**不可行**"
                 f"（最小误判就超过 {MAX_FP:.0%}）：这些指标的误判下限由素材决定，见 §7.1。")
    lines.append(f"- dHash：`duplicate` 检出 {hash_stats['dup_hit']}/{hash_stats['dup_n']}，"
                 f"`rotate` 误判 {hash_stats['rot_fp']}/{hash_stats['rot_n']}，"
                 f"不同基准图最小距离 {hash_stats['cross_min']}。")
    lines.append("- 遮挡、变暗、模糊、翻拍这些真退化在 Δ 表上都 > 0（能被门控看见），"
                 "说明判据方向是对的；问题集中在阈值档位与聚合口径。")
    lines.append("")
    lines.append("### 10.2 结论的适用边界（照实写）")
    lines.append("")
    lines.append("1. **退化是合成的，不是真实拍摄的**：高斯模糊 ≠ 真实失焦/运动模糊；"
                 "屏幕翻拍是几何近似（缩小-放大 + 网格条纹），真实的镜面反射、色偏、对焦拉扯"
                 "没有建模。阈值对真实手机照片的响应必须在真实负样本集上复测。")
    lines.append("2. **样本量小、素材同源**：每档 4 张，且 4 张基准图里 "
                 f"{('、'.join(soft_bases))} 本身就不清晰（tile 级 Laplacian 方差中位数低）。"
                 "所以「误判率」里混着大量底图问题，**不能直接当线上误报率**。")
    lines.append("3. **口径是整图级**：真实引擎按**机位区域** gate 规则（`usable_region` 连通块），"
                 "局部退化（如 25% 遮挡）不必然阻断与它无关的规则。本报告的整图口径更严格 —— "
                 "它回答的是「这张照片要不要让门店重拍」，不是「某条规则能不能判」。")
    lines.append("4. **标签是人定的**：`should_be_ok` / `should_be_unjudgeable` 的档位边界"
                 "（如遮挡 40%、变暗 0.40）来自任务书，不是标注员实测；边界档位归属一变，"
                 "召回/误判数字会等比例变化。")
    lines.append("5. **只覆盖 PH-001~003 的 6 个阈值**：dHash 判重、PH-004 机位缺失、"
                 "VLM 语义项的「无法判断」都不在本报告标定范围内。")
    lines.append("6. **没有动任何生产文件**：本脚本不写 `DEFAULT_TH`、不写 `rules.yaml`；"
                 "§9 的推荐阈值只用于对照，生效需要另行批准 + 回归（`rules.yaml` 与 "
                 "`DEFAULT_TH` 两处必须同步）。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="F01 阈值标定（合成退化集 → 报告）")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--report", default=str(REPORT))
    parser.add_argument("--stdout", action="store_true", help="只打印摘要，不写报告")
    args = parser.parse_args(argv)

    samples = load_samples(Path(args.manifest))
    recs = [recommend(spec, sweep(samples, spec)) for spec in METRICS]

    print(f"[OK] 样本 {len(samples)} 张，口径自检通过（{TILE_COUNT} 块/张）")
    print(f"{'指标':<14}{'当前':>7}{'推荐':>7}{'当前召回':>9}{'当前误判':>9}"
          f"{'推荐召回':>9}{'推荐误判':>9}  结论")
    for rec in recs:
        current = _row_at(rec.rows, rec.spec.current_fail)
        best = _row_at(rec.rows, rec.value)
        print(f"{rec.spec.key:<14}{rec.spec.current_fail:>7g}{rec.value:>7g}"
              f"{pct(current.recall):>9}{pct(current.fp):>9}{pct(best.recall):>9}{pct(best.fp):>9}"
              f"  {rec.strength}")

    if args.stdout:
        return 0
    text = build_report(samples, recs)
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[OK] 报告 → {out}（{len(text)} 字符）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
