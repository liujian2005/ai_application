#!/usr/bin/env python
"""参数敏感性分析：同一批真实照片在保守 / 默认 / 宽松三档参数下各跑一次完整检查，看结论会不会翻转。

用法：
    python eval/synth/sensitivity.py

产出：docs/output/参数敏感性分析.md

为什么要做：规则库 31 条里的品牌参数与质量阈值目前多是经验值。**一个参数该不该由品牌拍板，
取决于把它在合理范围内来回扳动之后、结论会不会变** —— 会变的参数必须写进品牌访谈清单。

口径说明（重要）：
- **全部用 mock provider（`agent.vlm.MockVLM`）**：不发任何网络请求、零成本、完全可复现。
  代价是 **VLM 类判据在此模式下测不到**（见报告「局限」）。
- 覆盖 7 个参数（任务要求的 6 个 + 控制实际命中的 `hang_vertical_max_deg`）：
  - 品牌参数（走 `agent.rules.apply_overrides`）：`empty_hang_ratio_max`、`spacing_cv_max`、
    `alignment_residual_max`、`tilt_deg_max`、`hang_vertical_max_deg`
  - 质量阈值（走 `Settings(thresholds=...)`）：`blur_fail`、`dark_fail`
- 三档「整组一起动」只能说明「结论会不会变」，**单参数 OAT** 才能说明是谁让它变的；
  再补一张「实测判据值 vs 阈值」与「翻转点」表，说明为什么不敏感/在哪里才翻转。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.config import Settings  # noqa: E402
from agent.engine import PhotoCtx, camera_tiles, inspect, judge_rule, usable_region  # noqa: E402
from agent.quality_gate import DEFAULT_TH, TILE_COUNT, analyze_photo  # noqa: E402
from agent.rules import apply_overrides, load_rules  # noqa: E402
from agent.vlm import MockVLM  # noqa: E402

REPORT = PROJECT_ROOT / "docs" / "output" / "参数敏感性分析.md"
PHOTOS_DIR = PROJECT_ROOT / ".research"

# 照片 → 机位（与 docs/output/真实链路验证.md 一致）
PHOTOS: tuple[tuple[str, str], ...] = (
    ("store1.jpg", "挂装正面"),
    ("store2.jpg", "侧挂区"),
    ("store3.jpg", "叠装中岛"),
    ("store4.jpg", "挂装近景"),
)

# 参数 → (保守 / 默认 / 宽松)。默认值必须与 rules.yaml / DEFAULT_TH 一致（脚本会自检）
PARAMS: dict[str, tuple[float, float, float]] = {
    "empty_hang_ratio_max": (0.20, 0.30, 0.40),
    "spacing_cv_max": (0.25, 0.35, 0.45),
    "alignment_residual_max": (0.04, 0.06, 0.10),
    "tilt_deg_max": (1.5, 2.0, 3.0),
    "hang_vertical_max_deg": (5.0, 8.0, 12.0),
    "blur_fail": (80.0, 60.0, 40.0),
    "dark_fail": (55.0, 45.0, 35.0),
}

# 参数 → 直接受它影响的规则（用于「实测判据值 / 翻转点」定位）
PARAM_RULES: dict[str, tuple[str, ...]] = {
    "empty_hang_ratio_max": ("HG-006",),
    "spacing_cv_max": ("HG-003",),
    "alignment_residual_max": ("DP-002",),
    "tilt_deg_max": ("CS-004",),
    "hang_vertical_max_deg": ("HG-004",),
    # 质量阈值不直连某条规则：它通过"送审区域还剩多少"影响所有需要 ok/warn 的规则
    "blur_fail": ("HG-003", "HG-004", "DP-002", "CS-004"),
    "dark_fail": ("HG-003", "HG-004", "DP-002", "CS-004"),
}

# 判据指标（报告里展示实测值用）：规则 → (metrics 键, 阈值键)
METRIC_KEYS: dict[str, tuple[str, str]] = {
    "HG-003": ("cv", "cv_max"),
    "HG-004": ("outlier_ratio", "max_outlier_ratio"),
    "HG-006": ("empty_ratio", "empty_ratio_max"),
    "DP-002": ("residual_ratio", "residual_max"),
    "CS-004": ("median_deg", "max_deg"),
}

# 翻转点扫描范围（只扫直接受影响的规则，不跑整条链路，速度快）
FLIP_RANGE: dict[str, tuple[float, float, float]] = {
    "empty_hang_ratio_max": (0.05, 1.00, 0.05),
    "spacing_cv_max": (0.05, 1.00, 0.05),
    "alignment_residual_max": (0.01, 0.40, 0.01),
    "tilt_deg_max": (0.50, 20.0, 0.50),
    "hang_vertical_max_deg": (1.0, 30.0, 1.0),
    "blur_fail": (20.0, 300.0, 10.0),
    "dark_fail": (5.0, 150.0, 5.0),
}

LEVELS = ("保守", "默认", "宽松")
DEFAULT_LEVEL = 1
# 实测判据与规则内阈值相差不到这个比例 → 视为「擦边」（结论不稳，换批样本就会翻）
EDGE_MARGIN = 0.25
STATE_CN = {"finding": "问题", "suspect": "疑似", "cannot": "无法判断", "clear": "无问题"}


@dataclass
class RunResult:
    label: str
    level: str
    params: dict[str, float]
    result: str
    result_reason: str
    sufficiency: float
    findings: list[dict]
    suspects: list[dict]
    cannot: list[str]
    states: dict[str, str]
    summary: dict


def load_photos() -> list[tuple[str, str, np.ndarray]]:
    photos: list[tuple[str, str, np.ndarray]] = []
    for name, camera in PHOTOS:
        path = PHOTOS_DIR / name
        if not path.exists():
            raise SystemExit(f"缺少素材 {path}（见 eval/README.md「素材获取」）")
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"无法解码 {path}")
        photos.append((name, camera, image))
    return photos


def check_defaults() -> list[str]:
    """默认档必须与规则库 / DEFAULT_TH 的现状一致，否则报告会误导人。"""
    problems: list[str] = []
    ruleset = load_rules()
    for key in PARAMS:
        if key in DEFAULT_TH:
            shipped = float(DEFAULT_TH[key])
        else:
            if key not in ruleset.brand_params:
                problems.append(f"rules.yaml 里没有 brand_params.{key}")
                continue
            shipped = float(ruleset.brand_params[key])
        if abs(shipped - PARAMS[key][DEFAULT_LEVEL]) > 1e-9:
            problems.append(f"{key} 默认档 {PARAMS[key][DEFAULT_LEVEL]:g} ≠ 现状 {shipped:g}")
    return problems


def split_params(params: dict[str, float]) -> tuple[dict, dict]:
    """按参数归属拆成 (品牌参数, 质量阈值)。"""
    brand = {k: v for k, v in params.items() if k not in DEFAULT_TH}
    thresholds = {k: v for k, v in params.items() if k in DEFAULT_TH}
    return brand, thresholds


def build_ctxs(photos: list[tuple[str, str, np.ndarray]], thresholds: dict) -> list[PhotoCtx]:
    ctxs: list[PhotoCtx] = []
    for index, (name, camera, image) in enumerate(photos, start=1):
        ctxs.append(PhotoCtx(id=f"p{index}", filename=name, image=image, camera=camera,
                             quality=analyze_photo(image, camera, th=thresholds or None)))
    return ctxs


def run_once(photos: list[tuple[str, str, np.ndarray]], params: dict[str, float],
             label: str, level: str) -> RunResult:
    brand, thresholds = split_params(params)
    ruleset = apply_overrides(load_rules(), brand)
    cfg = Settings(provider="mock", thresholds=thresholds,
                   data_dir=Path(tempfile.mkdtemp(prefix="sens_")))
    report = inspect(
        [{"id": f"p{i}", "filename": name, "camera": camera, "image": image}
         for i, (name, camera, image) in enumerate(photos, start=1)],
        {"inspection_id": f"sens_{label}", "store_id": "SENS", "store_name": "",
         "submitted_at": datetime.now().isoformat(timespec="seconds")},
        cfg, ruleset, client=MockVLM(thresholds),
    )

    check_ids = [rule.id for rule in ruleset.check_rules]
    states = {rule_id: "clear" for rule_id in check_ids}
    for entry in report.cannot_judge:
        states[entry.rule_id] = "cannot"
    for finding in report.suspects:
        states[finding.rule_id] = "suspect"
    for finding in report.findings:
        states[finding.rule_id] = "finding"

    def brief(finding) -> dict:
        return {"rule_id": finding.rule_id, "severity": finding.severity.value,
                "status": finding.status.value, "confidence": round(finding.confidence, 2),
                "camera": finding.camera, "issue": finding.issue}

    return RunResult(
        label=label, level=level, params=dict(params),
        result=report.result.value, result_reason=report.result_reason,
        sufficiency=report.evidence_sufficiency,
        findings=[brief(f) for f in report.findings],
        suspects=[brief(f) for f in report.suspects],
        cannot=[c.rule_id for c in report.cannot_judge],
        states=states, summary=report.summary.model_dump(),
    )


def preset_params(level: int) -> dict[str, float]:
    return {key: values[level] for key, values in PARAMS.items()}


def oat_params(key: str, level: int) -> dict[str, float]:
    params = preset_params(DEFAULT_LEVEL)
    params[key] = PARAMS[key][level]
    return params


def state_diff(base: RunResult, other: RunResult) -> list[str]:
    return [f"{rule_id}: {STATE_CN.get(base.states.get(rule_id, '?'), '?')}"
            f"→{STATE_CN.get(state, '?')}"
            for rule_id, state in other.states.items()
            if base.states.get(rule_id) != state]


def probe_metric(photos, rule_id: str, value: float, key: str) -> dict:
    """只判一条规则，返回它的 verdict（用于取实测判据值）。"""
    brand, thresholds = split_params({**preset_params(DEFAULT_LEVEL), key: value})
    ruleset = apply_overrides(load_rules(), brand)
    cfg = Settings(provider="mock", thresholds=thresholds, data_dir=Path(tempfile.mkdtemp()))
    ctxs = build_ctxs(photos, thresholds)
    return judge_rule(ctxs, ruleset.get(rule_id), cfg, MockVLM(thresholds), ruleset)


def metric_table(photos) -> list[str]:
    """实测判据值 vs 三档阈值：说明「为什么（不）敏感」。"""
    lines = ["| 参数 | 规则 | 实测判据值（默认档） | 保守 | 默认 | 宽松 | 余量（默认档） |",
             "|---|---|---|---|---|---|---|"]
    for key, rules in PARAM_RULES.items():
        if key in DEFAULT_TH:
            continue
        for rule_id in rules:
            verdict = probe_metric(photos, rule_id, PARAMS[key][DEFAULT_LEVEL], key)
            metric_key, th_key = METRIC_KEYS[rule_id]
            measured = verdict.metrics.get(metric_key)
            threshold = verdict.metrics.get(th_key)
            spans = f"{PARAMS[key][0]:g} | {PARAMS[key][1]:g} | {PARAMS[key][2]:g} |"
            if verdict.metrics.get("insufficient_samples") or measured is None:
                why = verdict.metrics.get("reason") or "判据未产出可比较的量化值"
                lines.append(f"| `{key}` | `{rule_id}` | —（**判据拒答**，不是余量问题：{why}） | "
                             f"{spans} — |")
                continue
            measured_text = (f"{measured}（阈值 {threshold}）" if rule_id != "CS-004"
                             else f"中位 {measured}°（最大 {verdict.metrics.get('max_dev_deg')}°，"
                                  f"{verdict.metrics.get('n_lines')} 条长线；实测阈值 {threshold}）")
            margin = None if threshold is None else abs(float(threshold) - float(measured))
            lines.append(f"| `{key}` | `{rule_id}` | {measured_text} | {spans} "
                         f"{'—' if margin is None else f'{margin:g}'} |")
    return lines


def flip_points(photos) -> tuple[list[str], dict]:
    """翻转点：从默认值出发**向两侧**扫，取最近的一次状态变化（向小值 / 向大值各一次）。"""
    lines = ["| 参数 | 规则 | 默认档状态 | 向小值翻转 | 向大值翻转 | 判定 |",
             "|---|---|---|---|---|---|"]
    data: dict[str, dict] = {}
    base = preset_params(DEFAULT_LEVEL)
    for key, rules in PARAM_RULES.items():
        rule_id = rules[0]
        start, stop, step = FLIP_RANGE[key]
        default_value = base[key]
        base_state = STATE_CN.get(probe_metric(photos, rule_id, default_value, key).kind, "?")
        found: dict[str, tuple[float, str] | None] = {"down": None, "up": None}
        for direction in ("down", "up"):
            value = default_value - step if direction == "down" else default_value + step
            while (value >= start - 1e-9) if direction == "down" else (value <= stop + 1e-9):
                verdict = probe_metric(photos, rule_id, round(value, 4), key)
                state = STATE_CN.get(verdict.kind, verdict.kind)
                if state != base_state:
                    found[direction] = (round(value, 4), state)
                    break
                value += -step if direction == "down" else step
        conservative, _default, lenient = PARAMS[key]
        lo, hi = min(conservative, lenient), max(conservative, lenient)
        in_band = [item for item in found.values() if item and lo <= item[0] <= hi]
        if in_band:
            verdict_text = f"**在测试区间内就会翻**（{in_band[0][0]:g} → {in_band[0][1]}）→ 必须品牌拍板"
        elif any(found.values()):
            nearest = min((item for item in found.values() if item), key=lambda item: item[0])
            verdict_text = f"翻点在区间外（最近 {nearest[0]:g} → {nearest[1]}）→ 区间内安全"
        else:
            verdict_text = f"扫描范围 [{start:g}, {stop:g}] 内不存在翻转点 → 该参数在此样本上无法触发"
        fmt = lambda item: "—" if item is None else f"{item[0]:g} → {item[1]}"  # noqa: E731
        lines.append(f"| `{key}` | `{rule_id}` | {base_state} | {fmt(found['down'])} | "
                     f"{fmt(found['up'])} | {verdict_text} |")
        data[key] = {"rule": rule_id, "default": default_value, "state": base_state,
                     "down": found["down"], "up": found["up"], "in_band": bool(in_band)}
    return lines, data


def edge_cases(photos) -> list[str]:
    """擦边判定：实测判据离规则内阈值很近的规则 —— 结论不稳定，换批照片就会翻。"""
    notes: list[str] = []
    for key, rules in PARAM_RULES.items():
        if key in DEFAULT_TH:
            continue
        for rule_id in rules:
            verdict = probe_metric(photos, rule_id, PARAMS[key][DEFAULT_LEVEL], key)
            metric_key, th_key = METRIC_KEYS[rule_id]
            measured, threshold = verdict.metrics.get(metric_key), verdict.metrics.get(th_key)
            if verdict.metrics.get("insufficient_samples") or measured is None or not threshold:
                continue
            gap = abs(float(threshold) - float(measured))
            relative = gap / abs(float(threshold))
            if relative <= EDGE_MARGIN:
                notes.append(f"- `{rule_id}`（`{key}`={PARAMS[key][DEFAULT_LEVEL]:g}）：实测 "
                             f"`{metric_key}`={measured} vs 规则内阈值 `{th_key}`={threshold}，"
                             f"余量 {gap:g}（相对 {relative:.0%}）→ **擦边**，"
                             f"换一批照片或换一个送审区域就可能翻面")
    return notes


def quality_impact(photos, thresholds: dict) -> list[tuple[str, dict]]:
    """质量阈值 → 送审区域：每张照片在"需要 ok/warn"时还剩多少可用区域。"""
    ctxs = build_ctxs(photos, thresholds)
    out: list[tuple[str, dict]] = []
    for ctx in ctxs:
        camera = ctx.camera
        tiles = list(camera_tiles(ctx, camera))          # 机位关注的块（不是全部 24 块）
        ok = sum(1 for t in tiles if t.status == "ok")
        warn = sum(1 for t in tiles if t.status == "warn")
        fail = sum(1 for t in tiles if t.status == "fail")
        height, width = ctx.image.shape[:2]
        area = float(width * height)
        ok_region = usable_region(ctx, camera, "ok")
        warn_region = usable_region(ctx, camera, "warn")
        out.append((ctx.filename, {
            "status": ctx.quality.status, "ok": ok, "warn": warn, "fail": fail,
            "total": len(tiles),
            "ok_area": (ok_region["area"] / area) if ok_region else 0.0,
            "warn_area": (warn_region["area"] / area) if warn_region else 0.0,
        }))
    return out


def md_findings(run: RunResult) -> str:
    if not run.findings:
        return "—"
    return "、".join(f"`{f['rule_id']}`({f['severity']}·{f['status']}·{f['confidence']})"
                     for f in run.findings)


def build_report(presets: list[RunResult], oats: dict[str, dict[str, RunResult]],
                 base: RunResult, check_ids: list[str],
                 metrics_md: list[str], flips_md: list[str], edges_md: list[str],
                 flip_data: dict, impacts: dict[str, list[tuple[str, dict]]]) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines: list[str] = []
    lines.append("# 参数敏感性分析（品牌参数 × 质量阈值，保守 / 默认 / 宽松）")
    lines.append("")
    lines.append(f"- 生成时间：{now}")
    lines.append("- 生成方式：`python eval/synth/sensitivity.py`（本文件由脚本生成，可重复运行）")
    lines.append("- 样本：`.research/store1..4.jpg`（4 张真实店铺照片，只读）+ 机位"
                 "「挂装正面 / 侧挂区 / 叠装中岛 / 挂装近景」")
    lines.append("- 模型：**mock provider**（`agent.vlm.MockVLM`，零网络请求、零成本、可复现）")
    lines.append("- **本报告不改任何参数**，只回答一个问题：**哪些参数一改就翻转结论**。")
    lines.append("")

    lines.append("## 1. 三档参数与结论对照")
    lines.append("")
    lines.append("| 参数 | 保守 | 默认 | 宽松 | 归属 |")
    lines.append("|---|---|---|---|---|")
    for key, values in PARAMS.items():
        owner = "质量阈值 `DEFAULT_TH`" if key in DEFAULT_TH else "品牌参数 `rules.yaml`"
        lines.append(f"| `{key}` | {values[0]:g} | {values[1]:g} | {values[2]:g} | {owner} |")
    lines.append("")
    lines.append("| 档位 | 门店结论 | findings | suspects | 无法判断 | 证据充分度 |")
    lines.append("|---|---|---|---|---|---|")
    for run in presets:
        lines.append(f"| {run.level} | **{run.result}** | {len(run.findings)} | {len(run.suspects)} | "
                     f"{len(run.cannot)} | {run.sufficiency:.0%} |")
    lines.append("")
    for run in presets:
        lines.append(f"- **{run.level}** findings：{md_findings(run)}"
                     + ("；suspects：" + "、".join(f"`{f['rule_id']}`" for f in run.suspects)
                        if run.suspects else ""))
    lines.append("")
    lines.append("> 门店结论为什么一直是「无法判断」：本批只给了 4 个机位，而 `rules.yaml` 的"
                 "`meta.required_cameras` 有 5 个（缺 橱窗模特 / 鞋包配件 / 通道与消防）。"
                 "按「安全优先」的判定表，**只有出现高/中严重度 finding 时结论才会变成「不合规」**；"
                 "所以翻转信号主要看 findings 集合与严重度，而不是单看 result 那一格。")
    lines.append("")
    lines.append("### 1.1 全部检查项的三档状态对照")
    lines.append("")
    lines.append("| 规则 | 保守 | 默认 | 宽松 | 会不会变 |")
    lines.append("|---|---|---|---|---|")
    for rule_id in check_ids:
        cells = [STATE_CN.get(run.states.get(rule_id, "?"), "?") for run in presets]
        flips = "**会变**" if len(set(cells)) > 1 else "不变"
        lines.append(f"| `{rule_id}` | {cells[0]} | {cells[1]} | {cells[2]} | {flips} |")
    lines.append("")

    lines.append("## 2. 单参数敏感性（OAT：只动一个参数，其余保持默认）")
    lines.append("")
    lines.append("三档对比只能说明「结论会不会变」，OAT 才能说明**是谁让它变的**。")
    lines.append("")
    lines.append("| 参数 | 方向 | 取值 | 门店结论 | findings | suspects | 相对默认档的状态变化 |")
    lines.append("|---|---|---|---|---|---|---|")
    sensitive: list[tuple[str, list[str]]] = []
    for key in PARAMS:
        changes_all: list[str] = []
        for level in (0, 2):
            run = oats[key][LEVELS[level]]
            diff = state_diff(base, run)
            changes_all.extend(diff)
            result_note = run.result + ("" if run.result == base.result else " ← **变了**")
            lines.append(f"| `{key}` | {LEVELS[level]} | {run.params[key]:g} | {result_note} | "
                         f"{len(run.findings)} | {len(run.suspects)} | "
                         f"{'；'.join(diff) if diff else '无'} |")
        if changes_all:
            sensitive.append((key, sorted(set(changes_all))))
    lines.append("")
    lines.append("### 2.1 为什么不敏感：实测判据值 vs 阈值")
    lines.append("")
    lines.append("「不敏感」有两种完全不同的原因：**(a) 实测值离阈值还有余量**（参数确实没用上），"
                 "**(b) 判据根本没走到阈值比较**（拒答/样本不足）。下表把两者分开。")
    lines.append("")
    lines.extend(metrics_md)
    lines.append("")
    lines.append("### 2.2 翻转点：参数要扳到哪里才会翻")
    lines.append("")
    lines.append("从默认值出发**向两侧**扫，记录规则状态最近的一次变化（只重判直接受影响的规则，"
                 "不跑整条链路）。「测试区间」= 保守值 ~ 宽松值。")
    lines.append("")
    lines.extend(flips_md)
    lines.append("")
    lines.append("**擦边判定**（实测判据离规则内阈值不到 "
                 f"{EDGE_MARGIN:.0%} 的规则）：这类规则的结论不稳定，"
                 "换一批照片/换一个送审区域就可能翻面 —— 它们比「参数敏感」更值得警惕，"
                 "因为问题不在参数的取值，而在判据本身的分辨能力。")
    lines.append("")
    if edges_md:
        lines.extend(edges_md)
    else:
        lines.append("- 本次没有实测值贴阈值的规则。")
    lines.append("")

    lines.append("## 3. 质量阈值（`blur_fail` / `dark_fail`）对送审区域的影响")
    lines.append("")
    lines.append("质量阈值不直接判规则，它决定「送审区域还剩多少」：`usable_region` 是引擎里"
                 "真正决定某条规则能不能判的东西（没有可用连通块 → 该规则输出「无法判断」）。"
                 "所以这里直接量它，而不是看 mock 的规则结论。")
    lines.append("")
    lines.append("| 照片（机位） | 档位 | 整图状态 | 机位区域 ok/warn/fail | 可用 ok 区面积（占全图） | "
                 "可用 warn 区面积（占全图） |")
    lines.append("|---|---|---|---|---|---|")
    for level_name in LEVELS:
        for name, data in impacts[level_name]:
            camera = dict(PHOTOS)[name]
            lines.append(f"| {name}（{camera}） | {level_name} | {data['status']} | "
                         f"{data['ok']}/{data['warn']}/{data['fail']}（共 {data['total']} 块） | "
                         f"{data['ok_area']:.1%} | {data['warn_area']:.1%} |")
    lines.append("")
    lines.append("读法：")
    lines.append("")
    lines.append("- 块数只统计**该机位关注的块**（如「挂装正面」= 中间两行共 12 块），"
                 "不是整图 24 块；面积占比的分母是整图面积，所以 20% 已经相当于"
                 "该机位区域内近一半的块可用。")
    lines.append("- 面积占比掉到 0 = **该机位的规则被整片门控**（全部输出「无法判断」）。"
                 "本批 4 张照片在保守档（`blur_fail=80`）下 store1/2/3 仍有可用区域，"
                 "只有 store4 一直是 0（浅景深近景，与 `docs/output/真实链路验证.md` §8 的记录一致）。")
    lines.append("- 也就是说：**这批照片的可用区域足够大**，质量阈值在 40–80 / 35–55 区间内"
                 "推不动规则结论 —— 这是「不敏感」的另一种来源，不是阈值不重要。")
    lines.append("")

    lines.append("## 4. 结论：哪些参数必须由品牌拍板")
    lines.append("")
    if sensitive:
        lines.append("**整组三档或 OAT 下会改变规则状态的参数**：")
        lines.append("")
        for key, diff in sensitive:
            owner = "质量阈值" if key in DEFAULT_TH else "品牌参数"
            lines.append(f"- `{key}`（{owner}，{PARAMS[key][0]:g} / {PARAMS[key][1]:g} / "
                         f"{PARAMS[key][2]:g}）：{'；'.join(diff)}")
        lines.append("")
    else:
        lines.append("在 4 张照片的 mock 跑批里，**没有任何参数改变过规则状态** —— "
                     "但下面的「翻转点」表说明这不是因为参数无所谓，而是因为实测值离阈值还有距离。")
        lines.append("")
    stable = [key for key in PARAMS if key not in {item[0] for item in sensitive}]
    if stable:
        lines.append("**本次测试范围内不敏感的参数**（可先按默认值上线，不必占用品牌访谈时间）"
                     "—— 括号里是 §2.2 的最近翻转点与离默认值的距离：")
        lines.append("")
        for key in stable:
            info = flip_data.get(key, {})
            items = [item for item in (info.get("down"), info.get("up")) if item]
            if items:
                nearest = min(items, key=lambda item: abs(item[0] - info["default"]))
                gap = abs(nearest[0] - info["default"])
                tail = (f"最近翻转点 {nearest[0]:g} → {nearest[1]}，"
                        f"离默认值 {info['default']:g} 还有 {gap:g}")
            else:
                tail = "扫描范围内没有翻转点（判据在本样本上走不到阈值比较）"
            lines.append(f"- `{key}`（`{info.get('rule', '—')}` {info.get('state', '—')}）：{tail}")
        lines.append("")
    lines.append("判读规则（本报告的一致性口径）：")
    lines.append("")
    lines.append("1. 参数值变但**没有任何规则状态变化** → 该参数在本次样本上不敏感；")
    lines.append("2. 规则在 `问题 ↔ 无问题`、`问题 ↔ 无法判断` 之间跳 → **必须由品牌拍板**"
                 "（它直接决定门店被不被判不合规）；")
    lines.append("3. 只有在 `疑似 ↔ 无问题` 之间跳 → 影响面小（进复核清单而非结论），可后置；")
    lines.append("4. **判据根本没走到阈值比较**（拒答/样本不足）的参数 → 不是「不敏感」，"
                 "而是**当前样本上不可标定**，必须换样本或修判据；")
    lines.append("5. 翻转点落在合理区间外的参数 → 说明合理区间是安全的，默认值可保留。")
    lines.append("")
    lines.append("三档整组对比（交叉验证 OAT）：")
    lines.append("")
    for run in presets:
        diff = state_diff(base, run)
        lines.append(f"- {run.level} 档：门店结论 **{run.result}**，findings {len(run.findings)} 条"
                     + (f"，相对默认档变化：{'；'.join(diff)}" if diff else "，与默认档完全一致"))
    lines.append("")

    lines.append("## 5. 局限（照实写）")
    lines.append("")
    lines.append("1. **mock 模式下 VLM 类判据测不到**：mock 对 23/27 条规则直接拒答"
                 "（`hit=None` → 状态恒为「无法判断」），所以像 `consistency`（HG-001/002 衣架一致性）、"
                 "`min_px_per_item`（目标最小像素，决定模型能不能看清）、"
                 "`stack_min_items/max_items`（计数区间）这类参数，**本报告无法给出敏感度结论**；"
                 "质量阈值对它们的影响也被这次拒答掩盖了（见下条）。")
    lines.append("2. **质量阈值的作用被 mock 拒答掩盖**：`blur_fail`/`dark_fail` 真正的杀伤面是"
                 "「本来能判的规则变成无法判断」，而 mock 下那 23 条本来就是无法判断 —— "
                 "所以 §2 的 OAT 表看不出变化。要看这一点必须用**真实模型 + 更差的照片**"
                 "（成本量级见 `docs/output/真实链路验证.md` §5）。")
    lines.append("3. **样本只有 4 张照片 / 4 个机位**：敏感度不代表 300 家店的分布。"
                 "与货架形态强相关的参数（`empty_hang_ratio_max`、`spacing_cv_max`）换一批构图就会变。")
    lines.append("4. **门槛效应**：缺 3 个必需机位，整店结论被「材料不全」压成「无法判断」，"
                 "参数只有在推出一条高/中严重度 finding 时才可能把结论推成「不合规」。"
                 "机位齐全的真实业务里翻转门槛更低 —— 本报告**低估**敏感度，不是高估。")
    lines.append("5. **判据实现里的抗误报设计会影响敏感度**：例如 `CS-004` 用**中位偏角**"
                 "（而非最大偏角）判倾斜，`HG-006` 在杆件/衣物都没检出时直接拒答 —— "
                 "这些是刻意的稳健性设计，但也意味着对应参数在这些照片上永远不会触发。"
                 "要测它们必须构造针对性样本（倾斜货架、空挂货架的特写）。")
    lines.append("6. **参数之间会互相抵消**：三档整组一起动时，一个参数的作用可能被另一个参数的"
                 "反方向效果掩盖；判断「敏感与否」以 OAT 表为准。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="参数敏感性分析（mock，零成本）")
    parser.add_argument("--report", default=str(REPORT))
    parser.add_argument("--stdout", action="store_true", help="只打印摘要，不写报告")
    args = parser.parse_args(argv)

    problems = check_defaults()
    if problems:
        raise SystemExit("默认档与现状不一致，先修脚本再跑：\n  - " + "\n  - ".join(problems))

    photos = load_photos()
    ruleset = load_rules()
    check_ids = [rule.id for rule in ruleset.check_rules]

    presets = [run_once(photos, preset_params(level), f"preset_{LEVELS[level]}", LEVELS[level])
               for level in range(len(LEVELS))]
    base = presets[DEFAULT_LEVEL]
    oats: dict[str, dict[str, RunResult]] = {}
    for key in PARAMS:
        oats[key] = {LEVELS[level]: run_once(photos, oat_params(key, level),
                                             f"oat_{key}_{LEVELS[level]}", LEVELS[level])
                     for level in (0, 2)}

    print(f"[OK] {len(LEVELS)} 档整组 + {len(PARAMS)} × 2 个 OAT 跑完（mock，零网络请求）")
    print(f"{'档位':<6}{'结论':<8}{'findings':>9}{'suspects':>9}  命中规则")
    for run in presets:
        print(f"{run.level:<6}{run.result:<8}{len(run.findings):>9}{len(run.suspects):>9}  "
              f"{'、'.join(f['rule_id'] for f in run.findings) or '—'}")
    changed = [key for key in PARAMS if state_diff(base, oats[key]['保守'])
               or state_diff(base, oats[key]['宽松'])]
    print(f"[OAT 敏感参数] {'、'.join(changed) if changed else '无'}")

    if args.stdout:
        return 0
    impacts = {level: quality_impact(photos, split_params(preset_params(i))[1])
               for i, level in enumerate(LEVELS)}
    flips_md, flip_data = flip_points(photos)
    text = build_report(presets, oats, base, check_ids,
                        metric_table(photos), flips_md, edge_cases(photos), flip_data, impacts)
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[OK] 报告 → {out}（{len(text)} 字符）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
