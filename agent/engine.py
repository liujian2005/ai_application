"""判定引擎：把"照片 + 规则库"变成契约化的检查报告。

设计要点（见 ADR-0002 / ADR-0004）：
- 判定与 IO 分离：judge_rule 是纯函数（不打磁盘、不发网络以外的副作用），证据图由主循环落盘。
- 三类结果物理分离：findings（确定）/ suspects（低置信，待督导确认）/ cannot_judge（T1 补拍、T2 人工）。
- 高危项只报警不判定：severity=高 ⇒ requires_human（契约不变量）。
- 宁可说"不知道"：证据不足、参数缺失、样本不足一律不给结论。
"""
from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import report as report_mod
from .config import DEFAULT_COMPLIANCE_MIN_SUFFICIENCY, Settings
from .contract import (
    Action,
    CannotJudge,
    ContractViolation,
    Finding,
    Method,
    Photo,
    PhotoQuality,
    ReasonType,
    Report,
    Result,
    Severity,
    Status,
    Summary,
    check_invariants,
    deadline_for,
    new_inspection_id,
)
from .cv_checks import (
    color_sequence,
    edge_alignment,
    even_spacing_of_points,
    hanging_occupancy,
    spacing_evenness,
    tilt_angles,
    verticality,
)
from .detect import locate_targets, normalize_camera, regions_for_camera, target_px_ok
from .quality_gate import (
    TILE_COLS,
    TILE_ROWS,
    analyze_photo,
    annotate_quality,
    dhash,
    hamming,
    save_pil_image,
    tile_region,
)
from .rules import Rule, RuleSet
from .vlm import get_client

log = logging.getLogger(__name__)


def safe_media_name(filename: str, pid: str, used: set[str]) -> str:
    """原图落盘用的安全文件名：去路径、限字符、同批去重。

    前端"原图定位（红框）"直接用 `/media/{inspection_id}/{photos[].filename}`，
    因此原图必须按原文件名落盘（见《接口契约总表》§1 的 /media 路由）。
    """
    raw = Path(str(filename or "")).name.strip()
    name = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in raw)
    if not name or name in {".", ".."}:
        name = f"{pid}.jpg"
    if not Path(name).suffix:
        name = f"{name}.jpg"
    if name in used:
        name = f"{pid}_{name}"
    used.add(name)
    return name


def _to_pil(image):
    from PIL import Image

    return Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))

QUALITY_RANK = {"fail": 0, "warn": 1, "ok": 2}
DUPLICATE_DISTANCE = 5

# 遮挡语义：模型在自己判"看不清"时给出的命中，一律不得当结论（看不清永远不算不合规）
OCCLUSION_WORDS = ("遮挡", "被挡", "挡住", "看不清", "无法辨认")

# 计数类规则（observation=count）：模型只报件数，hit 由引擎按 threshold 计算
COUNT_PADDINGS = (0, 60, 120)   # 围绕目标 bbox 的三次抖动裁剪（px）：固定裁剪下 temp=0 采样完全一致，
                                # 只有抖动裁剪才能暴露计数的不稳定（真实链路验证.md §4.2）
COUNT_CONF_CAP = 0.6            # 计数类置信度上限：即便模型自报 0.9 也封顶 0.6
COUNT_NEAR_BOUNDARY = 1         # 与阈值边界相距 ≤ 1 件 → 计数不确定，不给确定结论
COUNT_QUOTE_LIMIT = 160         # 写进 issue 的模型原话长度上限

# 品牌参数 → (规则, 该规则 threshold 中的键)：让 configurable 真正生效
BRAND_TO_THRESHOLD: dict[str, tuple[str, str]] = {
    "spacing_cv_max": ("HG-003", "cv_max"),
    "hang_vertical_max_deg": ("HG-004", "max_angle_deg"),
    "empty_hang_ratio_max": ("HG-006", "empty_ratio_max"),
    "stack_min_items": ("DP-001", "min_items"),
    "stack_max_items": ("DP-001", "max_items"),
    "alignment_residual_max": ("DP-002", "residual_max"),
    "tilt_deg_max": ("CS-004", "max_deg"),
    "shoes_spacing_cv_max": ("SH-003", "cv_max"),
    "color_sequence": ("HG-005", "color_sequence"),
    "price_tag_group_rule": ("PT-001", "group_rule"),
}

# CV 规则 → 判据：从 metrics 取哪个键、与 threshold 的哪个键比较
CV_DISPATCH: dict[str, dict] = {
    "HG-003": {"fn": spacing_evenness, "metric": "cv", "threshold": "cv_max",
               "negative": "同组衣架间距不均匀", "kind": "region"},
    "HG-004": {"fn": verticality, "metric": "outlier_ratio", "threshold": "max_outlier_ratio",
               "negative": "部分衣物未自然垂直", "kind": "region"},
    "HG-006": {"fn": hanging_occupancy, "metric": "empty_ratio", "threshold": "empty_ratio_max",
               "negative": "存在大面积空挂", "kind": "region"},
    "DP-002": {"fn": edge_alignment, "metric": "residual_ratio", "threshold": "residual_max",
               "negative": "折叠前沿未对齐", "kind": "region"},
    "CS-004": {"fn": tilt_angles, "metric": "max_dev_deg", "threshold": "max_deg",
               "negative": "层板/挂杆疑似倾斜", "kind": "image"},
    "SH-003": {"fn": None, "metric": "cv", "threshold": "cv_max",
               "negative": "商品间距不等", "kind": "targets"},
    "HG-005": {"fn": None, "metric": "agreement", "threshold": None,
               "negative": "色序与品牌标准不符", "kind": "targets"},
}


@dataclass
class PhotoCtx:
    id: str
    filename: str
    image: np.ndarray
    camera: str
    quality: PhotoQuality


@dataclass
class Verdict:
    kind: str                      # finding | suspect | clear | cannot
    rule: Rule
    photo_id: str | None = None
    camera: str | None = None
    bbox: list[int] | None = None
    issue: str = ""
    confidence: float = 0.0
    severity: Severity | None = None
    method: Method | None = None
    reason_type: ReasonType | None = None
    action: Action | None = None
    reason: str = ""
    requires_human: bool = False
    metrics: dict = field(default_factory=dict)

    @property
    def judged(self) -> bool:
        """是否给出了确定结论（用于 evidence_sufficiency）。"""
        return self.kind in {"finding", "suspect", "clear"}


# ─────────────────────────── 工具 ───────────────────────────

def effective_threshold(rule: Rule, brand_params: dict) -> dict:
    """把品牌参数同步进规则阈值：configurable 的规则真正可被品牌覆盖。"""
    out = dict(rule.threshold)
    for key in rule.brand_param_keys:
        mapping = BRAND_TO_THRESHOLD.get(key)
        if mapping and mapping[0] == rule.id and key in brand_params:
            out[mapping[1]] = brand_params[key]
    return out


def region_for_bbox(bbox: list[int], size: list[int]) -> str:
    x, y, w, h = bbox
    cx, cy = x + w / 2.0, y + h / 2.0
    row = min(TILE_ROWS - 1, max(0, int(cy / max(1, size[1] / TILE_ROWS))))
    col = min(TILE_COLS - 1, max(0, int(cx / max(1, size[0] / TILE_COLS))))
    return tile_region(row, col)


def region_bbox_for(ctx: PhotoCtx, camera: str, need: str | None = None) -> list[int]:
    """送审区域：取满足质量要求的最大连通块（need 为空时按 ok→warn→fail 逐级放宽）。"""
    info = None
    for level in ([need] if need else ["ok", "warn", "fail"]):
        info = usable_region(ctx, camera, level)
        if info:
            break
    if info:
        return info["bbox"]
    keys = set(regions_for_camera(camera))
    boxes = [t.bbox for t in ctx.quality.tiles if t.key in keys]
    if not boxes:
        h, w = ctx.image.shape[:2]
        return [0, 0, w, h]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def worst_status(ctx: PhotoCtx, camera: str, need: str = "ok") -> str:
    """区域质量：有可用连通块时取其最差 tile 状态；否则返回全区域最差（表示该区域不可用）。"""
    info = usable_region(ctx, camera, need)
    if info:
        return info["status"]
    tiles = camera_tiles(ctx, camera)
    if not tiles:
        return "fail"
    return min((t.status for t in tiles), key=lambda s: QUALITY_RANK.get(s, 0))


def reasons_for(ctx: PhotoCtx, camera: str) -> list[str]:
    keys = set(regions_for_camera(camera))
    tiles = [t for t in ctx.quality.tiles if t.key in keys] or list(ctx.quality.tiles)
    bad = [t for t in tiles if t.status == "fail"] or [t for t in tiles if t.status == "warn"]
    seen: list[str] = []
    for tile in bad:
        for reason in tile.reasons:
            if reason not in seen:
                seen.append(reason)
    return seen[:3]


def camera_tiles(ctx: PhotoCtx, camera: str) -> list:
    keys = set(regions_for_camera(camera))
    tiles = [t for t in ctx.quality.tiles if t.key in keys]
    return tiles or list(ctx.quality.tiles)


def _tile_rc(key: str) -> tuple[int, int]:
    try:
        row, col = str(key)[1:].split("c")
        return int(row), int(col)
    except Exception:
        return -1, -1


def usable_region(ctx: PhotoCtx, camera: str, need: str = "ok") -> dict | None:
    """返回"可用区域"：满足质量要求的 tile 的最大四邻域连通块。

    这是目标级评估的落点：
    - 不能因为画面角落有一块过暗，就否掉整张照片（否则所有精细检查项全被阻断）；
    - 也不能用"全图最好的一块"代表整张图（那会拿局部清晰去掩盖证据不足）；
    - 连通块保证送审的区域是连成一片的实景，而不是拼起来的碎片。
    """
    need_rank = QUALITY_RANK.get(need, 2)
    good = {_tile_rc(t.key): t for t in camera_tiles(ctx, camera)
            if QUALITY_RANK.get(t.status, 0) >= need_rank}
    if not good:
        return None

    best: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for start in good:
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            row, col = stack.pop()
            comp.append((row, col))
            for nxt in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if nxt in good and nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(comp) > len(best):
            best = comp

    boxes = [good[rc].bbox for rc in best]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    status = min((good[rc].status for rc in best), key=lambda s: QUALITY_RANK.get(s, 0))
    return {"bbox": [x0, y0, x1 - x0, y1 - y0], "status": status,
            "area": sum(b[2] * b[3] for b in boxes), "n_tiles": len(best)}


def retake_hint(rule: Rule) -> str:
    return f"建议补拍：{rule.remediation}"


def missing_required_cameras(ruleset: RuleSet, ctxs: list[PhotoCtx]) -> list[str]:
    """本批次缺少的必需机位（meta.required_cameras）。

    缺任一必需机位 → 整店级"材料不全"，结论降级为"无法判断"（grill-决策记录.md D3-F）；
    但**已确认的高/中严重度 finding 不被降级**——"材料不全"只能阻止宣布"合规"，
    不能阻止宣布"不合规"（真实链路验证.md §9）。
    """
    present = {ctx.camera for ctx in ctxs}
    return [camera for camera in ruleset.required_cameras if camera not in present]


def _cv_verdict(ctx: PhotoCtx, rule: Rule, params: dict, client) -> Verdict:
    spec = CV_DISPATCH[rule.id]
    camera = ctx.camera
    region = region_bbox_for(ctx, camera)
    try:
        if spec["kind"] == "targets":
            targets = locate_targets(ctx.image, camera, rule, vlm=client)
            boxes = [t["bbox"] for t in targets if target_px_ok(t["bbox"], rule.min_px_per_item)]
            if len(boxes) < 2:
                return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE,
                               f"可用的商品目标仅 {len(boxes)} 个，无法判断{rule.title}。{retake_hint(rule)}",
                               Method.CV_GEOMETRY if rule.id == "SH-003" else Method.CV_COLOR)
            if rule.id == "HG-005":
                res = color_sequence(ctx.image, boxes, params=params)
            else:
                centers = [(b[0] + b[2] // 2, b[1] + b[3] // 2) for b in boxes]
                res = even_spacing_of_points(centers, params=params)
            anchor_bbox = _union(boxes)
        else:
            fn = spec["fn"]
            res = fn(ctx.image, region, params=params) if spec["kind"] == "region" \
                else fn(ctx.image, None, params=params)
            anchor_bbox = region if spec["kind"] == "region" else [0, 0, ctx.image.shape[1], ctx.image.shape[0]]
    except Exception as exc:  # CV 异常不得中断整批
        log.warning("CV 判据 %s 执行失败：%s", rule.id, exc)
        return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                       f"{rule.title} 的自动判定执行失败（{type(exc).__name__}），请人工确认",
                       rule.method)

    metrics = dict(res.get("metrics") or {})
    confidence = float(res.get("confidence") or 0.0)
    route = metrics.get("route_hint", "conclusion")
    verdict_text = str(res.get("verdict") or "")

    if route == "cannot_judge" or verdict_text == "无法判断":
        reason = str(metrics.get("reason") or f"证据不足，无法判断{rule.title}")
        return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN, reason, rule.method, metrics=metrics)
    if route == "retake":
        reason = str(metrics.get("reason") or f"{rule.title} 不可判")
        return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE, f"{reason}。{retake_hint(rule)}",
                       rule.method, metrics=metrics)

    metric_key = spec["metric"]
    threshold_key = spec["threshold"]
    value = metrics.get(metric_key)
    threshold = params.get(threshold_key) if threshold_key else None

    if value is None:
        return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                       f"{rule.title} 缺少可比较的量化指标，无法判断", rule.method, metrics=metrics)

    if rule.id == "HG-005":
        hit = verdict_text == "色序不符"
    elif rule.id == "HG-004":
        hit = verdict_text == "不垂直"
    elif rule.id in {"HG-003", "SH-003"}:
        hit = verdict_text == "不均匀"
    elif rule.id == "HG-006":
        hit = verdict_text == "大面积空挂"
    elif rule.id == "DP-002":
        hit = verdict_text == "前沿错位"
    elif rule.id == "CS-004":
        # 抗"单条杂线误报"：要求至少 3 条近水平长直线，且**中位偏角**超阈值。
        # 单张未做透视校正的照片，水平线本身就有 1–3° 透视偏差，看最大值会把斜撑、道具、
        # 边缘线也判成"货架倾斜"，所以看中位数（多数线是否整体歪了）。
        n_lines = int(metrics.get("n_lines") or 0)
        median = metrics.get("median_deg")
        hit = (verdict_text == "倾斜" and n_lines >= 3 and median is not None
               and abs(float(median)) > float(threshold or 0))
    else:
        hit = bool(threshold is not None and value is not None and float(value) > float(threshold))

    if not hit:
        return Verdict(kind="clear", rule=rule, photo_id=ctx.id, camera=camera,
                       confidence=confidence, method=rule.method, metrics=metrics)

    if rule.id == "HG-004":
        ratio = metrics.get("outlier_ratio")
        detail = (f"{float(ratio):.0%} 的衣物轮廓偏角超过阈值" if ratio is not None
                  else "存在偏角超阈值的衣物轮廓")
        issue = f"{spec['negative']}：{detail}"
    elif rule.id == "CS-004":
        issue = (f"{spec['negative']}（近水平长直线 {metrics.get('n_lines')} 条，"
                 f"中位偏角 {metrics.get('median_deg')}°，阈值 {threshold}°）")
    else:
        issue = f"{spec['negative']}（{metric_key}={value}，阈值={threshold}，判定：{verdict_text}）"

    _apply_special_cases(rule, metrics, issue_holder := {"issue": issue})

    kind = "suspect" if (confidence < 0.5 or route == "suspect") else "finding"
    return Verdict(kind=kind, rule=rule, photo_id=ctx.id, camera=camera,
                   bbox=anchor_bbox, issue=issue_holder["issue"],
                   confidence=confidence, severity=rule.severity, method=rule.method,
                   requires_human=rule.requires_human or kind == "suspect", metrics=metrics)


def _apply_special_cases(rule: Rule, metrics: dict, holder: dict) -> None:
    """规则级的现实例外处理。"""
    if rule.id == "SH-001" and metrics.get("display_prop"):
        holder["issue"] += "（疑似单只陈列道具，请确认后再整改）"
    if rule.id == "CS-002" and metrics.get("in_customer_area") is False:
        holder["issue"] += "（若位于顾客动线则需清理）"


def _vlm_verdict(ctx: PhotoCtx, rule: Rule, cfg: Settings, client, params: dict) -> Verdict:
    camera = ctx.camera
    qstatus = worst_status(ctx, camera)
    region = region_bbox_for(ctx, camera)

    target_bbox = None
    if rule.method == Method.VLM_LOCAL:
        targets = locate_targets(ctx.image, camera, rule, vlm=client)
        usable = [t for t in targets if target_px_ok(t["bbox"], rule.min_px_per_item)]
        if targets and not usable:
            return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE,
                           f"目标过小（需 ≥{rule.min_px_per_item}px），无法判断{rule.title}。{retake_hint(rule)}",
                           rule.method)
        if usable:
            target_bbox = max(usable, key=lambda t: t["bbox"][2] * t["bbox"][3])["bbox"]

    if observation_mode(rule) == "count":
        # 计数类：只问件数、不问合规（B1），三次抖动裁剪投票（B2）
        return _count_verdict(ctx, rule, cfg, client, params,
                              target_bbox or region, qstatus)

    bbox = target_bbox or (region if rule.method == Method.VLM_LOCAL else None)
    try:
        res = client.judge(ctx.image, rule, bbox=bbox,
                           context={"camera": camera, "region_status": qstatus,
                                    "brand_params": params})
    except Exception as exc:
        log.warning("VLM 判定 %s 失败：%s", rule.id, exc)
        return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                       f"{rule.title} 的模型调用失败（{type(exc).__name__}），请人工确认", rule.method)

    confidence = float(getattr(res, "confidence", 0.0) or 0.0)
    hit = getattr(res, "hit", None)
    issue = getattr(res, "issue", None)
    raw = dict(getattr(res, "raw", {}) or {})
    is_mock = str(getattr(client, "provider", "")) == "mock"

    # PT-003：读不清时不得判不合规，只能输出"内容无法判断"
    if rule.id == "PT-003":
        if hit:
            return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE,
                           f"价签内容无法判断：{issue or '文字不可辨识'}。{retake_hint(rule)}",
                           rule.method, metrics=raw)
        if hit is None:
            return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE,
                           f"价签内容无法判断：文字不可辨识。{retake_hint(rule)}", rule.method, metrics=raw)
        return Verdict(kind="clear", rule=rule, photo_id=ctx.id, camera=camera,
                       confidence=confidence, method=rule.method, metrics=raw)

    if hit is None:
        if is_mock:
            # 占位模型"不具备能力" ≠ 照片"证据不足"：这类条目标记 provider_limited，
            # 不计入证据充分度的分母；否则演示模式下的充分度会被系统性低估。
            raw = {**raw, "provider_limited": True}
            return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                           "演示模式占位模型不具备该检查项的判定能力，需人工确认", rule.method, metrics=raw)
        detail = f"（模型反馈：{issue}）" if issue else ""
        if rule.on_low_confidence == "human":
            return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                           f"照片证据不足{detail}，无法判断{rule.title}，需现场确认", rule.method, metrics=raw)
        return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE,
                       f"照片证据不足{detail}，无法判断{rule.title}。{retake_hint(rule)}", rule.method, metrics=raw)

    if not hit:
        return Verdict(kind="clear", rule=rule, photo_id=ctx.id, camera=camera,
                       confidence=confidence, method=rule.method, metrics=raw)

    issue_text = issue or f"疑似{rule.title}"
    occluded = _occlusion_word(issue_text)
    if occluded:
        # A1：模型自己都说"被遮挡/看不清"，就不能当结论（看不清永远不算不合规）
        return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE,
                       f"疑似被遮挡，无法确认，请补拍（模型原话：{issue_text}）。{retake_hint(rule)}",
                       rule.method, metrics={**raw, "occlusion": occluded})

    resolved_bbox = getattr(res, "bbox", None) or bbox or region
    kind = "suspect" if (confidence < cfg.confidence_threshold or rule.on_low_confidence == "suspect"
                         and confidence < cfg.confidence_threshold) else "finding"
    severity = rule.severity
    metrics = raw
    if rule.id == "SH-001" and (raw.get("display_prop") or "道具" in issue_text):
        severity = Severity.LOW
        issue_text += "（疑似单只陈列道具，请确认后再整改）"
    return Verdict(kind=kind, rule=rule, photo_id=ctx.id, camera=camera, bbox=resolved_bbox,
                   issue=issue_text, confidence=confidence, severity=severity, method=rule.method,
                   requires_human=rule.requires_human or kind == "suspect", metrics=metrics)


def observation_mode(rule: Rule) -> str:
    """判定模式：``count`` = 模型只报观察量（件数由引擎判合规）；``hit`` = 模型自己判命中。"""
    return "count" if str(getattr(rule, "observation", "") or "").strip() == "count" else "hit"


def _occlusion_word(text: str | None) -> str:
    """命中文案里出现的遮挡字样（空串表示没有）。"""
    body = str(text or "")
    for word in OCCLUSION_WORDS:
        if word in body:
            return word
    return ""


def _pad_bbox(bbox: list[int], width: int, height: int, pad: int) -> list[int]:
    """围绕 bbox 加 padding（同一张照片上抖动裁剪范围）。"""
    x, y, bw, bh = (int(v) for v in bbox)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width, x + bw + pad), min(height, y + bh + pad)
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


def _count_quote(samples: list[dict], median: float) -> str:
    """取件数最接近中位数的样本原话（只作依据留痕，不参与判定）。"""
    quoted = [s for s in samples if s.get("issue")]
    if not quoted:
        return ""
    ranked = [s for s in quoted if s.get("count") is not None]
    best = min(ranked, key=lambda s: abs(float(s["count"]) - median)) if ranked else quoted[0]
    text = " ".join(str(best["issue"]).split())
    return text if len(text) <= COUNT_QUOTE_LIMIT else text[:COUNT_QUOTE_LIMIT] + "…"


def _with_quote(issue: str, quote: str) -> str:
    return f"{issue}（模型原话：{quote}）" if quote else issue


def _count_verdict(ctx: PhotoCtx, rule: Rule, cfg: Settings, client, params: dict,
                   base_bbox: list[int], qstatus: str) -> Verdict:
    """计数类规则的判定：模型只报件数，合规由引擎算（真实链路验证.md §4.4）。

    - B1：``hit = count < min_items or count > max_items``，issue 文案由引擎生成，模型原话附在后面；
    - B2：三次不同 padding 各问一次，取**中位件数**；极值差 > 1 → 计数不稳定，只给疑似；
    - B3：置信度 ``min(模型自报值, 0.6)``；件数贴近阈值边界时不给确定结论；
    - B4：三次样本全为 None → 无法判断（T1 补拍），绝不猜数字。
    """
    height, width = ctx.image.shape[:2]
    counts: list[int] = []
    confidences: list[float] = []
    samples: list[dict] = []
    for pad in COUNT_PADDINGS:
        bbox = _pad_bbox(base_bbox, width, height, pad)
        try:
            res = client.judge(ctx.image, rule, bbox=bbox,
                               context={"camera": ctx.camera, "region_status": qstatus,
                                        "brand_params": params, "count_pad": pad})
        except Exception as exc:      # 单次采样失败不得中断整条规则
            log.warning("计数判定 %s（padding=%s）失败：%s", rule.id, pad, exc)
            continue
        count = getattr(res, "count", None)
        confidence = float(getattr(res, "confidence", 0.0) or 0.0)
        samples.append({"pad": pad, "bbox": bbox,
                        "count": None if count is None else int(count),
                        "confidence": round(confidence, 4),
                        "issue": getattr(res, "issue", None)})
        if count is not None:
            counts.append(int(count))
            confidences.append(confidence)

    metrics: dict = {"observation": "count", "paddings": list(COUNT_PADDINGS),
                     "samples": samples, "counts": counts}

    # B4：三样本全 None → 不猜数字
    if not counts:
        if str(getattr(client, "provider", "")) == "mock":
            metrics["provider_limited"] = True
            return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                           "演示模式占位模型不具备该检查项的判定能力，需人工确认",
                           rule.method, metrics=metrics)
        first_issue = next((s["issue"] for s in samples if s.get("issue")), None)
        detail = f"（模型反馈：{first_issue}）" if first_issue else ""
        return _cannot(rule, ctx, ReasonType.T1, Action.RETAKE,
                       f"计数结果不可用：{len(COUNT_PADDINGS)} 次裁剪均未给出件数{detail}，"
                       f"无法判断{rule.title}。{retake_hint(rule)}", rule.method, metrics=metrics)

    min_items, max_items = params.get("min_items"), params.get("max_items")
    if min_items is None or max_items is None:
        return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                       f"{rule.title} 缺少可比较的计数阈值（min_items/max_items），无法判断",
                       rule.method, metrics=metrics)
    min_items, max_items = float(min_items), float(max_items)

    median = float(statistics.median(counts))
    spread = max(counts) - min(counts)
    confidence = min(sum(confidences) / len(confidences), COUNT_CONF_CAP)   # B3：封顶 0.6
    quote = _count_quote(samples, median)
    bbox = _clip(base_bbox, width, height)
    metrics.update({"median": median, "spread": spread, "min_items": min_items,
                    "max_items": max_items, "confidence": round(confidence, 4),
                    "model_quote": quote})
    shown = f"{median:g}"

    if spread > COUNT_NEAR_BOUNDARY:
        issue = (f"件数不稳定（{len(COUNT_PADDINGS)} 次裁剪分别读出 "
                 f"{'/'.join(str(c) for c in counts)} 件，极差 {spread}），"
                 f"疑似{rule.title}，请人工复核")
        return Verdict(kind="suspect", rule=rule, photo_id=ctx.id, camera=ctx.camera, bbox=bbox,
                       issue=_with_quote(issue, quote), confidence=confidence,
                       severity=rule.severity, method=rule.method, requires_human=True,
                       metrics=metrics)

    if not (median < min_items or median > max_items):
        return Verdict(kind="clear", rule=rule, photo_id=ctx.id, camera=ctx.camera,
                       confidence=confidence, method=rule.method, metrics=metrics)

    near_boundary = min(abs(median - min_items), abs(median - max_items)) <= COUNT_NEAR_BOUNDARY
    if near_boundary and confidence < cfg.confidence_threshold:
        # B3 的落点：件数只比阈值多/少 1 件时，计数本身有 ±1 不确定（实测 4/5/7/8 摆动），
        # 封顶后的置信度 < 阈值 → 不给确定结论，转疑似交人工复核。
        issue = (f"本堆可见 {shown} 件，位于阈值 {min_items:g}–{max_items:g} 件边界附近，"
                 f"计数存在 ±1 不确定，疑似{rule.title}，请人工复核")
        return Verdict(kind="suspect", rule=rule, photo_id=ctx.id, camera=ctx.camera, bbox=bbox,
                       issue=_with_quote(issue, quote), confidence=confidence,
                       severity=rule.severity, method=rule.method, requires_human=True,
                       metrics=metrics)

    over = median > max_items
    issue = f"本堆可见 {shown} 件，{'超过上限' if over else '少于下限'} {max_items if over else min_items:g} 件"
    return Verdict(kind="finding", rule=rule, photo_id=ctx.id, camera=ctx.camera, bbox=bbox,
                   issue=_with_quote(issue, quote), confidence=confidence,
                   severity=rule.severity, method=rule.method,
                   requires_human=rule.requires_human, metrics=metrics)


def _cannot(rule: Rule, ctx: PhotoCtx | None, reason_type: ReasonType, action: Action,
            reason: str, method: Method, metrics: dict | None = None) -> Verdict:
    return Verdict(kind="cannot", rule=rule, photo_id=ctx.id if ctx else None,
                   camera=ctx.camera if ctx else None, reason_type=reason_type, action=action,
                   reason=reason, method=method, metrics=metrics or {})


def _union(boxes: list[list[int]]) -> list[int]:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


# ─────────────────────────── 单规则判定 ───────────────────────────

def judge_rule(ctxs: list[PhotoCtx], rule: Rule, cfg: Settings, client, ruleset: RuleSet) -> Verdict:
    """对一条规则给出判定（纯函数，不落盘）。"""
    if rule.method == Method.HUMAN:
        return _cannot(rule, ctxs[0] if ctxs else None, ReasonType.T2, Action.HUMAN,
                       f"{rule.title}：照片无法判断，需人工/现场确认", rule.method)

    candidates = [c for c in ctxs if not rule.cameras or c.camera in rule.cameras]
    if rule.cameras and any(c.camera == "未指定" for c in ctxs) and not candidates:
        cams = "、".join(rule.cameras)
        return _cannot(rule, None, ReasonType.T1, Action.RETAKE,
                       f"缺少【{cams}】机位照片：{rule.title} 无法判断（PH-004）。{retake_hint(rule)}",
                       rule.method)
    if not candidates:
        cams = "、".join(rule.cameras) if rule.cameras else "任意"
        return _cannot(rule, None, ReasonType.T1, Action.RETAKE,
                       f"缺少【{cams}】机位照片：{rule.title} 无法判断（PH-004）。{retake_hint(rule)}",
                       rule.method)

    need = rule.min_quality
    regions: list[tuple[int, PhotoCtx, dict]] = []
    for candidate in candidates:
        info = usable_region(candidate, candidate.camera, need)
        if info:
            regions.append((int(info["area"]), candidate, info))
    if not regions:
        worst = max(candidates, key=lambda c: QUALITY_RANK.get(worst_status(c, c.camera, need), 0))
        reasons = "、".join(reasons_for(worst, worst.camera)) or "画面质量不合格"
        return _cannot(rule, worst, ReasonType.T1, Action.RETAKE,
                       f"{worst.filename} 的该区域照片{reasons}（要求：{need}），"
                       f"无法判断{rule.title}。{retake_hint(rule)}", rule.method)

    regions.sort(key=lambda item: item[0], reverse=True)
    _, ctx, info = regions[0]
    params = {**ruleset.brand_params, **effective_threshold(rule, ruleset.brand_params)}

    if rule.method in (Method.CV_GEOMETRY, Method.CV_COLOR, Method.CV_COUNT):
        if rule.id not in CV_DISPATCH:
            return _cannot(rule, ctx, ReasonType.T2, Action.HUMAN,
                           f"{rule.title} 暂无自动判据实现，需人工确认", rule.method)
        return _cv_verdict(ctx, rule, params, client)

    return _vlm_verdict(ctx, rule, cfg, client, params)


# ─────────────────────────── 主流程 ───────────────────────────

def inspect(photos: list[dict], meta: dict, cfg: Settings, ruleset: RuleSet, client=None) -> Report:
    if not photos:
        raise ContractViolation("没有可检查的照片")
    client = client or get_client(cfg)
    iid = meta.get("inspection_id") or new_inspection_id()
    submitted = meta.get("submitted_at") or datetime.now().isoformat(timespec="seconds")
    media_dir = cfg.media_dir_for(iid)

    # 1) 质量门控 + 反作弊
    ctxs: list[PhotoCtx] = []
    haystacks: dict[str, int] = {}
    used_names: set[str] = set()
    for item in photos:
        image = item["image"]
        camera = normalize_camera(item.get("camera"))
        quality = analyze_photo(image, camera, th=cfg.thresholds or None)
        annotated = media_dir / f"{item['id']}_quality.jpg"
        try:
            annotate_quality(image, quality, annotated, font_path=cfg.font_path)
            quality.annotated_url = f"/media/{iid}/{annotated.name}"
        except Exception as exc:
            log.warning("质量标注图生成失败 %s：%s", item["id"], exc)
        # 原图必须落盘：前端"原图定位（红框）"按 /media/{iid}/{filename} 取原图
        try:
            original_name = safe_media_name(item.get("filename", ""), item["id"], used_names)
            save_pil_image(_to_pil(image), media_dir / original_name)
        except Exception as exc:
            log.warning("原图落盘失败 %s：%s", item["id"], exc)
        ctxs.append(PhotoCtx(id=item["id"], filename=item.get("filename", item["id"]),
                             image=image, camera=camera, quality=quality))
        try:
            haystacks[item["id"]] = dhash(image)
        except Exception:
            haystacks[item["id"]] = -1

    photos_model: list[Photo] = []
    for idx, ctx in enumerate(ctxs):
        dup = None
        for other in ctxs[:idx]:
            a, b = haystacks.get(ctx.id, -1), haystacks.get(other.id, -1)
            if a >= 0 and b >= 0 and hamming(a, b) < DUPLICATE_DISTANCE:
                dup = other.id
                break
        h, w = ctx.image.shape[:2]
        photos_model.append(Photo(id=ctx.id, filename=ctx.filename, camera=ctx.camera,
                                  size=[w, h], quality=ctx.quality, duplicate_of=dup))

    # 2) 逐规则判定
    check_rules = list(ruleset.check_rules)
    verdicts = [judge_rule(ctxs, rule, cfg, client, ruleset) for rule in check_rules]

    # 3) 装配三分离 + 证据图
    findings: list[Finding] = []
    suspects: list[Finding] = []
    cannot: list[CannotJudge] = []
    by_id = {c.id: c for c in ctxs}
    counters = {"f": 0}
    base_dt = datetime.fromisoformat(submitted) if "T" in str(submitted) else datetime.now()

    for verdict in verdicts:
        rule = verdict.rule
        if verdict.kind == "clear":
            continue
        if verdict.kind == "cannot":
            cannot.append(CannotJudge(
                rule_id=rule.id, category=rule.category, title=rule.title,
                reason_type=verdict.reason_type or ReasonType.T2,
                reason=verdict.reason or f"{rule.title} 无法判断",
                camera=verdict.camera, photo_id=verdict.photo_id,
                action=verdict.action or Action.HUMAN))
            continue

        ctx = by_id.get(verdict.photo_id or "")
        bbox = verdict.bbox or ([0, 0, *ctx.image.shape[1::-1]] if ctx else [0, 0, 0, 0])
        if ctx is not None:
            bbox = _clip(bbox, ctx.image.shape[1], ctx.image.shape[0])
        counters["f"] += 1
        fid = f"f{counters['f']}"
        evidence_url = ""
        if ctx is not None:
            crop = media_dir / f"{fid}_{rule.id}_{ctx.id}.jpg"
            try:
                report_mod.save_evidence_crop(ctx.image, bbox, str(crop))
                evidence_url = f"/media/{iid}/{crop.name}"
            except Exception as exc:
                log.warning("证据图生成失败 %s：%s", rule.id, exc)
        region_name = region_for_bbox(bbox, [ctx.image.shape[1], ctx.image.shape[0]]) if ctx else ""
        finding = Finding(
            id=fid, rule_id=rule.id, category=rule.category, title=rule.title,
            issue=verdict.issue or f"疑似{rule.title}",
            standard=rule.statement, source=rule.source,
            region=f"{verdict.camera} · {region_name}" if region_name else (verdict.camera or "未指定"),
            camera=verdict.camera or "未指定", photo_id=verdict.photo_id or "",
            bbox=[int(v) for v in bbox],
            severity=verdict.severity or rule.severity,
            confidence=round(float(verdict.confidence), 3),
            status=Status.SUSPECT if verdict.kind == "suspect" else Status.CONFIRMED,
            requires_human=bool(verdict.requires_human),
            method=verdict.method or rule.method,
            evidence_url=evidence_url,
            remediation=rule.remediation,
            suggested_deadline=deadline_for(verdict.severity or rule.severity, base_dt),
        )
        (suspects if verdict.kind == "suspect" else findings).append(finding)

    # 4) 汇总与合规结论
    human_only = {r.id for r in check_rules if r.is_human}
    provider_limited = {v.rule.id for v in verdicts if v.metrics.get("provider_limited")}
    applicable_ids = {v.rule.id for v in verdicts
                      if v.rule.id not in human_only and v.rule.id not in provider_limited}
    judged = [v for v in verdicts if v.judged]
    judged_ids = {v.rule.id for v in judged if v.rule.id in applicable_ids}
    denom = len(applicable_ids) or 1
    sufficiency = round(len(judged_ids) / denom, 3)

    summary = Summary(
        high=sum(1 for f in findings if f.severity == Severity.HIGH),
        medium=sum(1 for f in findings if f.severity == Severity.MEDIUM),
        low=sum(1 for f in findings if f.severity == Severity.LOW),
        suspects=len(suspects), cannot_judge=len(cannot),
        judged_rules=len(judged_ids),
        total_rules=len(check_rules),
    )

    result, reason = _result_of(findings, sufficiency, cfg.compliance_min_sufficiency)
    if provider_limited:
        reason += (f"（演示模式：另有 {len(provider_limited)} 项因未接入视觉模型无法自动判定，"
                   f"已从证据充分度中排除，见报告中的无法判断清单）")
    missing_cameras = missing_required_cameras(ruleset, ctxs)
    if missing_cameras and not _blocking_finding(findings):
        # 整店级"材料不全"门控（A6，安全优先版——真实链路验证.md §9）：缺必需机位 → 不下整店结论，
        # 但**已确认的高/中严重度问题不受影响**。"材料不全"只能阻止宣布"合规"，不能把已确认的
        # 坏消息（尤其消防/疏散类）降级成"无法判断"；已判出的问题照常保留并展示。
        result = Result.UNKNOWN
        reason = _materials_reason(missing_cameras, findings, reason)
    report = Report(
        inspection_id=iid, store_id=str(meta.get("store_id") or ""),
        store_name=str(meta.get("store_name") or ""), submitted_at=submitted,
        provider=str(getattr(client, "provider", "mock")),
        model=getattr(client, "model", None),
        rules_version=ruleset.version, result=result, result_reason=reason,
        evidence_sufficiency=sufficiency, summary=summary,
        photos=photos_model, findings=findings, suspects=suspects, cannot_judge=cannot,
    )

    problems = check_invariants(report)
    total_accounted = len(findings) + len(suspects) + len(cannot) + len(
        [v for v in judged if v.kind == "clear"])
    if total_accounted != len(check_rules):
        problems.append(f"规则账目不平：{total_accounted} != {len(check_rules)}")
    if problems:
        raise ContractViolation("报告违反契约不变量：\n  - " + "\n  - ".join(problems))
    return report


def _clip(bbox: list[int], w: int, h: int) -> list[int]:
    x, y, bw, bh = (int(v) for v in bbox)
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    bw = max(1, min(bw, w - x))
    bh = max(1, min(bh, h - y))
    return [x, y, bw, bh]


def _low_findings_note(findings: list[Finding]) -> str:
    """低严重度 finding 的计数说明（"无法判断"时不能把已发现的问题藏起来）。"""
    low = sum(1 for f in findings if f.severity == Severity.LOW)
    return f"已发现 {low} 项低严重度问题，详见问题清单" if low else ""


def _blocking_finding(findings: list[Finding]) -> bool:
    """是否存在 高/中 严重度的 finding：这类已确认的问题不因材料不全而降级。"""
    return any(f.severity in (Severity.HIGH, Severity.MEDIUM) for f in findings)


def _materials_reason(missing: list[str], findings: list[Finding], detail: str) -> str:
    """整店级"材料不全"的结论文案（保留既有风格，并点名已发现的低严重度问题）。"""
    note = _low_findings_note(findings)
    parts = [f"材料不全：缺少【{'、'.join(missing)}】机位照片",
             "已完成的可判项与问题清单见下",
             "" if not note or note in detail else note]      # 明细里已有同一句就不重复写
    return "；".join(p for p in parts if p) + f"；本次判定明细：{detail}"


def _insufficient_reason(sufficiency: float, min_sufficiency: float) -> str:
    return (f"可判定的证据不足（证据充分度 {sufficiency:.0%}，门槛 {min_sufficiency:.0%}），"
            f"请先按拍摄引导补齐照片后重新检查")


def _result_of(findings: list[Finding], sufficiency: float,
               min_sufficiency: float = DEFAULT_COMPLIANCE_MIN_SUFFICIENCY) -> tuple[Result, str]:
    """整店结论，**顺序即优先级**（安全优先，见 docs/output/真实链路验证.md §9）。

    ① 有 高/中 严重度 finding → 不合规：**已确认的坏消息不需要完整材料或高充分度背书**
       （消防/疏散类问题的证据来自它自己的机位，不该被别的机位缺失或充分度不足抵消）；
    ② 有 低 严重度 finding → 不合规（充分度达标时；不足时由 ③ 降级并写明已发现的问题）；
    ③ 无 finding 时："合规"必须是**确实看到了**才给（``min_sufficiency``，默认 0.70）——
       充分度达标 → 合规，不足 → 无法判断（grill-决策记录.md D3-C）。

    整店级"材料不全"的门控由 ``inspect`` 叠加在本结果之上：它只能阻止宣布"合规"，
    不能阻止宣布"不合规"（``_materials_reason``）。
    """
    high = sum(1 for f in findings if f.severity == Severity.HIGH)
    medium = sum(1 for f in findings if f.severity == Severity.MEDIUM)
    low = sum(1 for f in findings if f.severity == Severity.LOW)
    if high or medium:
        parts = [p for p in (f"{high} 项高严重度" if high else "",
                             f"{medium} 项中严重度" if medium else "",
                             f"{low} 项低严重度" if low else "") if p]
        return Result.FAIL, "发现 " + "、".join(parts) + "问题，请按整改建议处理"
    if sufficiency < min_sufficiency:
        low_note = _low_findings_note(findings)
        reason = "；".join(p for p in (low_note, _insufficient_reason(sufficiency, min_sufficiency)) if p)
        return Result.UNKNOWN, reason
    if findings:
        return Result.FAIL, f"发现 {low} 项低严重度问题，请按整改建议处理"
    return Result.PASS, f"未发现不合规项（证据充分度 {sufficiency:.0%}）"


def build_summary(report: Report) -> Summary:
    return report.summary


def compute_result(findings: list[Finding], cannot_judge: list[CannotJudge],
                   judged_rules: int, applicable_rules: int,
                   min_sufficiency: float = DEFAULT_COMPLIANCE_MIN_SUFFICIENCY
                   ) -> tuple[Result, str, float]:
    denom = applicable_rules or 1
    return (*_result_of(findings, round(judged_rules / denom, 3), min_sufficiency),)
