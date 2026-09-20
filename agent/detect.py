"""机位路由与目标定位（L1 层：离线；`vlm` 为可选鸭子类型参数，本模块不 import vlm.py）。

契约：docs/prd/00-foundation/模块接口与实现约定.md §5。
设计红线：
- **不编造坐标**：启发式定位不到就返回 ``[]``（表示"无法定位"，由引擎转疑似/补拍或按整帧语义判定）；
  返回的 bbox 一律夹在图像范围内。
- 传入可用的 ``vlm`` 时优先采用它给回的 bbox（多目标规则除外，见 `locate_targets` 说明）。
- ``rules_for_camera`` 依赖 `agent/rules.py`（tickets 05）；该模块尚未落地时用 `try/except
  ImportError` 兼容，并支持只实现 `for_camera` 的注入对象。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .contract import Camera

try:  # agent/rules.py 可能尚未实现（tickets 05），缺了也不能阻塞本模块
    from .rules import Rule, RuleSet  # noqa: F401
except ImportError:  # pragma: no cover - 取决于同批次任务是否已产出 rules.py
    try:
        from agent.rules import Rule, RuleSet  # noqa: F401
    except ImportError:
        Rule = None  # type: ignore[assignment]
        RuleSet = None  # type: ignore[assignment]

TILE_COLS, TILE_ROWS = 6, 4
UNSPECIFIED = Camera.UNSPECIFIED.value


# ────────────────────────────── 机位归一化 ──────────────────────────────
def _norm_key(value) -> str:
    text = str(value).strip().lower()
    for ch in (" ", "\t", "\r", "\n", "_", "-", "－", ".", "/", "\\", "·", "　"):
        text = text.replace(ch, "")
    return text


# 枚举名（HANG_FRONT）与枚举值（挂装正面）都直接映射
_ALIASES: dict[str, str] = {m.value: m.value for m in Camera}
_ALIASES.update({m.name.lower().replace("_", ""): m.value for m in Camera})
_ALIASES.update({
    "挂装正面照": Camera.HANG_FRONT.value,
    "正面挂装": Camera.HANG_FRONT.value,
    "挂装区": Camera.HANG_FRONT.value,
    "正面挂装区": Camera.HANG_FRONT.value,
    "挂装整体": Camera.HANG_FRONT.value,
    "挂装近照": Camera.HANG_CLOSE.value,
    "挂装特写": Camera.HANG_CLOSE.value,
    "衣架近景": Camera.HANG_CLOSE.value,
    "侧挂": Camera.SIDE_HANG.value,
    "侧挂区照": Camera.SIDE_HANG.value,
    "侧挂杆": Camera.SIDE_HANG.value,
    "中岛": Camera.STACK.value,
    "叠装": Camera.STACK.value,
    "叠装区": Camera.STACK.value,
    "鞋包": Camera.SHOES.value,
    "鞋区": Camera.SHOES.value,
    "配件区": Camera.SHOES.value,
    "鞋子配件": Camera.SHOES.value,
    "价签": Camera.PRICE_TAG.value,
    "价签特写": Camera.PRICE_TAG.value,
    "价签照": Camera.PRICE_TAG.value,
    "通道": Camera.PASSAGE.value,
    "消防": Camera.PASSAGE.value,
    "通道消防": Camera.PASSAGE.value,
    "疏散通道": Camera.PASSAGE.value,
    "橱窗": Camera.WINDOW.value,
    "模特": Camera.WINDOW.value,
    "橱窗区": Camera.WINDOW.value,
    "全景照": Camera.OVERVIEW.value,
    "全店": Camera.OVERVIEW.value,
    "店铺全景": Camera.OVERVIEW.value,
    "unknown": UNSPECIFIED,
    "unspecified": UNSPECIFIED,
    "none": UNSPECIFIED,
    "其他": UNSPECIFIED,
})

# 关键词兜底（按顺序匹配，前面命中即返回）
_KEYWORD_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("挂装", "近景"), Camera.HANG_CLOSE.value),
    (("衣架", "近景"), Camera.HANG_CLOSE.value),
    (("价签",), Camera.PRICE_TAG.value),
    (("pricetag",), Camera.PRICE_TAG.value),
    (("通道",), Camera.PASSAGE.value),
    (("消防",), Camera.PASSAGE.value),
    (("橱窗",), Camera.WINDOW.value),
    (("模特",), Camera.WINDOW.value),
    (("侧挂",), Camera.SIDE_HANG.value),
    (("中岛",), Camera.STACK.value),
    (("叠装",), Camera.STACK.value),
    (("鞋包",), Camera.SHOES.value),
    (("配件",), Camera.SHOES.value),
    (("挂装",), Camera.HANG_FRONT.value),
    (("全景",), Camera.OVERVIEW.value),
)


def normalize_camera(camera) -> str:
    """把 None/空串/大小写不一致/别名统一成 `Camera` 枚举值；识别不了返回"未指定"。"""
    if camera is None:
        return UNSPECIFIED
    if isinstance(camera, Camera):
        return camera.value
    if not isinstance(camera, str):
        raw = getattr(camera, "value", None)
        if not isinstance(raw, str):
            return UNSPECIFIED
        camera = raw
    key = _norm_key(camera)
    if not key:
        return UNSPECIFIED
    if key in _ALIASES:
        return _ALIASES[key]
    for tokens, value in _KEYWORD_RULES:
        if all(t in key for t in tokens):
            return value
    return UNSPECIFIED


# ────────────────────────────── 机位 → 规则 ──────────────────────────────
def _rule_cameras(rule) -> tuple[str, ...]:
    cams = getattr(rule, "cameras", ()) or ()
    if isinstance(cams, str):
        return (cams,)
    try:
        return tuple(cams)
    except TypeError:
        return ()


def _rule_id(rule):
    return getattr(rule, "id", None)


def rules_for_camera(camera, ruleset) -> list:
    """返回该机位适用的规则；规则 `cameras` 为空视为任意机位。

    优先委托 `RuleSet.for_camera`；失败或缺 `rules` 属性时本地过滤。
    机位为"未指定"时只返回「任意机位」规则：不知道机位就不能套用机位专属标准。
    """
    if ruleset is None:
        return []
    cam = normalize_camera(camera)
    all_rules = list(getattr(ruleset, "rules", ()) or ())

    delegated = None
    if cam != UNSPECIFIED:
        for_camera = getattr(ruleset, "for_camera", None)
        if callable(for_camera):
            try:
                delegated = list(for_camera(cam))
            except Exception:  # 注入对象实现不完整时退回本地过滤
                delegated = None

    if not all_rules:
        return delegated if delegated is not None else []

    if delegated is None:
        return [r for r in all_rules if (not _rule_cameras(r)) or (cam in _rule_cameras(r))]

    # 委托结果 + 任意机位规则，按规则库原顺序输出（去重、稳定）
    keep = {id(r) for r in delegated}
    return [r for r in all_rules if id(r) in keep or not _rule_cameras(r)]


# ────────────────────────────── 机位 → 默认 tile ──────────────────────────────
def _keys(rows, cols) -> list[str]:
    return [f"r{r}c{c}" for r in rows for c in cols]


# 与 quality_gate 的 6×4 tile 命名（r{r}c{c}）严格一致：r0 上 / r1 中上 / r2 中下 / r3 下
_CAMERA_REGIONS: dict[str, list[str]] = {
    Camera.OVERVIEW.value: _keys(range(TILE_ROWS), range(TILE_COLS)),
    Camera.HANG_FRONT.value: _keys((1, 2), range(TILE_COLS)),
    Camera.HANG_CLOSE.value: _keys((1, 2), (1, 2, 3, 4)),
    Camera.SIDE_HANG.value: _keys((1, 2), range(TILE_COLS)),
    Camera.STACK.value: _keys((2, 3), range(TILE_COLS)),
    Camera.SHOES.value: _keys((2, 3), range(TILE_COLS)),
    Camera.PRICE_TAG.value: _keys((1, 2), (1, 2, 3, 4)),
    Camera.PASSAGE.value: _keys((3,), (0, 1, 4, 5)),
    Camera.WINDOW.value: _keys((1, 2, 3), (1, 2, 3, 4)),
    Camera.UNSPECIFIED.value: _keys((1, 2), range(TILE_COLS)),
}

_VALID_KEYS = set(_keys(range(TILE_ROWS), range(TILE_COLS)))


def regions_for_camera(camera) -> list[str]:
    """机位 → 默认关注的 tile key 列表（`r{row}c{col}`，6 列 4 行）。"""
    return list(_CAMERA_REGIONS.get(normalize_camera(camera), _CAMERA_REGIONS[UNSPECIFIED]))


def _parse_keys(keys) -> tuple[list[int], list[int]]:
    rows: list[int] = []
    cols: list[int] = []
    for key in keys or []:
        text = str(key)
        if len(text) < 4 or text[0] != "r" or "c" not in text:
            continue
        try:
            r_text, c_text = text[1:].split("c", 1)
            r, c = int(r_text), int(c_text)
        except ValueError:
            continue
        if 0 <= r < TILE_ROWS and 0 <= c < TILE_COLS:
            rows.append(r)
            cols.append(c)
    if not rows:
        rows, cols = list(range(TILE_ROWS)), list(range(TILE_COLS))
    return rows, cols


def _camera_roi(arr: np.ndarray, cam: str) -> tuple[int, int, int, int]:
    rows, cols = _parse_keys(regions_for_camera(cam))
    height, width = arr.shape[:2]
    x0 = int(min(cols) * width / TILE_COLS)
    x1 = int((max(cols) + 1) * width / TILE_COLS)
    y0 = int(min(rows) * height / TILE_ROWS)
    y1 = int((max(rows) + 1) * height / TILE_ROWS)
    x0, y0 = max(0, min(x0, width - 2)), max(0, min(y0, height - 2))
    x1, y1 = max(x0 + 2, min(x1, width)), max(y0 + 2, min(y1, height))
    return x0, y0, x1, y1


# ────────────────────────────── 目标定位 ──────────────────────────────
def target_px_ok(bbox, min_px) -> bool:
    """目标较短边是否 ≥ min_px（前置条件：目标太小 → 转补拍，不许猜，见 F02 要求 4）。"""
    if bbox is None:
        return False
    try:
        width, height = float(bbox[2]), float(bbox[3])
        need = float(min_px)
    except (TypeError, ValueError, IndexError):
        return False
    if not (math.isfinite(width) and math.isfinite(height) and math.isfinite(need)):
        return False
    return min(width, height) >= need


# 规则 → 定位策略。未列出的规则一律 "none"：宁可返回 [] 也不编造坐标。
_GROUP_RULES = frozenset({"HG-003", "HG-004", "HG-005", "HG-006", "DP-002", "CS-004"})
_ITEM_RULES = frozenset({"SH-001", "SH-002", "SH-003"})
_BLOB_RULES = frozenset({"DP-001", "DP-004"})

_MIN_CONF, _MAX_CONF = 0.30, 0.65
_MAX_ITEM_ASPECT = 6.0        # 商品竖带的最大高宽比（超过多为立柱/门框/货架边框）


def _strategy_for(rule) -> str:
    rid = str(_rule_id(rule) or "").strip().upper()
    if rid in _GROUP_RULES:
        return "group"
    if rid in _ITEM_RULES:
        return "items"
    if rid in _BLOB_RULES:
        return "blobs"
    return "none"


def _clip_bbox_wh(arr: np.ndarray, bbox, min_side: int = 4):
    """把 [x,y,w,h] 夹进图像范围；无效/过小返回 None。"""
    if bbox is None:
        return None
    try:
        x, y, w, h = (float(v) for v in list(bbox)[:4])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return None
    if w < 0 or h < 0:
        return None
    height, width = arr.shape[:2]
    x0 = max(0, int(math.floor(x)))
    y0 = max(0, int(math.floor(y)))
    x1 = min(width, int(math.ceil(x + w)))
    y1 = min(height, int(math.ceil(y + h)))
    if x1 - x0 < min_side or y1 - y0 < min_side:
        return None
    return [x0, y0, x1 - x0, y1 - y0]


def _vlm_locate(vlm, img, rule, cam: str):
    """调用 VLMClient.judge 取 bbox；不可用/无结果返回 None（绝不抛错到上层）。"""
    if vlm is None:
        return None
    judge = getattr(vlm, "judge", None)
    if not callable(judge):
        return None
    try:
        result = judge(img, rule, None, {"camera": cam, "purpose": "locate_targets"})
    except TypeError:
        try:
            result = judge(img, rule)
        except Exception:
            return None
    except Exception:
        return None
    bbox = getattr(result, "bbox", None)
    if bbox is None and isinstance(result, dict):
        bbox = result.get("bbox")
    clipped = _clip_bbox_wh(np.asarray(img), bbox)
    if clipped is None:
        return None
    conf = getattr(result, "confidence", None)
    if conf is None and isinstance(result, dict):
        conf = result.get("confidence")
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        conf = 0.5
    return clipped, max(0.0, min(1.0, conf))


# ── 启发式：前景分割 → 列/连通域分块 ──
def _foreground_mask(region_bgr: np.ndarray):
    if region_bgr.ndim == 2:
        gray = region_bgr.astype(np.float32)
    else:
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    height, width = gray.shape[:2]
    strip = max(2, int(round(height * 0.06)))
    bg_src = np.concatenate([gray[:strip, :].ravel(), gray[:, :2].ravel(), gray[:, -2:].ravel()])
    bg = float(np.median(bg_src))
    noise = float(np.std(gray[:strip, :]))
    thr = max(16.0, 3.0 * noise + 8.0)
    mask = np.abs(gray - bg) > thr
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool), gray


def _occupancy_flags(occupancy: np.ndarray, absolute: float, relative: float, cap: float) -> np.ndarray:
    """列/行占用阈值：取「绝对下限」与「相对最强占用」中的较大者，但不超过 cap。

    相对项让"只占画面一小段高度的商品"也能被切出来，绝对项挡住纯噪声。
    """
    top = float(occupancy.max()) if occupancy.size else 0.0
    threshold = min(cap, max(absolute, relative * top))
    return occupancy >= threshold


def _runs(flags: np.ndarray, min_len: int, gap_tol: int = 0):
    out: list[list[int]] = []
    n = int(flags.size)
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        out.append([i, j])
        i = j
    if gap_tol > 0:
        merged: list[list[int]] = []
        for run in out:
            if merged and run[0] - merged[-1][1] <= gap_tol:
                merged[-1][1] = run[1]
            else:
                merged.append(list(run))
        out = merged
    return [r for r in out if (r[1] - r[0]) >= min_len]


def _column_items(mask: np.ndarray, max_items: int = 16) -> list[list[int]]:
    width = mask.shape[1]
    min_w = max(6, int(round(0.01 * width)))
    occ = mask.mean(axis=0)
    flags = _occupancy_flags(occ, absolute=0.06, relative=0.30, cap=0.25)
    bands = _runs(flags, min_w, gap_tol=max(1, int(round(0.01 * width))))
    items: list[list[int]] = []
    for bx0, bx1 in bands:
        rows = np.where(mask[:, bx0:bx1].mean(axis=1) >= 0.2)[0]
        if rows.size < 2:
            continue
        by0, by1 = int(rows[0]), int(rows[-1]) + 1
        if (by1 - by0) < 4:
            continue
        # 商品不会是极端细长的竖条：>6:1 的竖带多为立柱/门框/货架边框
        if (by1 - by0) > _MAX_ITEM_ASPECT * (bx1 - bx0):
            continue
        items.append([bx0, by0, bx1 - bx0, by1 - by0])
    items.sort(key=lambda b: b[0])
    return items[:max_items]


def _blob_items(mask: np.ndarray, max_items: int = 12) -> list[list[int]]:
    height, width = mask.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    area_min = max(64.0, 0.004 * height * width)
    items: list[list[int]] = []
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < area_min or bw < max(8, 0.01 * width) or bh < max(8, 0.01 * height):
            continue
        aspect = bw / max(1.0, float(bh))
        if aspect > 4.0 or aspect < 0.15:     # 叠堆/商品大致方正，细长物多为干扰
            continue
        items.append([x, y, bw, bh])
    items.sort(key=lambda b: b[0])
    return items[:max_items]


def _roi_list(arr: np.ndarray, cam: str) -> list[tuple[int, int, int, int]]:
    rois = [_camera_roi(arr, cam)]
    height, width = arr.shape[:2]
    if rois[0] != (0, 0, width, height):
        rois.append((0, 0, width, height))    # 机位默认区域没找到目标时，退回整幅画面再找一次
    return rois


def _heuristic_targets(arr: np.ndarray, cam: str, strategy: str, label: str) -> list[dict]:
    for rx0, ry0, rx1, ry1 in _roi_list(arr, cam):
        region = arr[ry0:ry1, rx0:rx1]
        mask, _ = _foreground_mask(region)
        if mask.size == 0 or float(mask.mean()) < 0.01:
            continue
        boxes = _column_items(mask) if strategy == "items" else _blob_items(mask)
        targets: list[dict] = []
        for bx, by, bw, bh in boxes:
            clipped = _clip_bbox_wh(arr, [rx0 + bx, ry0 + by, bw, bh])
            if clipped is None:
                continue
            density = float(mask[by:by + bh, bx:bx + bw].mean())
            conf = min(_MAX_CONF, max(_MIN_CONF, 0.35 + 0.3 * min(1.0, density / 0.5)))
            targets.append({"bbox": clipped, "label": label, "confidence": round(conf, 3)})
        if targets:
            return targets
    return []


def _group_target(arr: np.ndarray, cam: str, label: str) -> list[dict]:
    """整组目标（挂装组 / 叠装层板区）：取机位区域内前景的列×行包围盒。"""
    for rx0, ry0, rx1, ry1 in _roi_list(arr, cam):
        region = arr[ry0:ry1, rx0:rx1]
        mask, _ = _foreground_mask(region)
        if mask.size == 0 or float(mask.mean()) < 0.01:
            continue
        height, width = mask.shape
        flags = _occupancy_flags(mask.mean(axis=0), absolute=0.05, relative=0.25, cap=0.15)
        bands = _runs(flags, max(4, int(round(0.01 * width))),
                      gap_tol=max(1, int(round(0.02 * width))))
        rows = np.where(mask.mean(axis=1) >= 0.05)[0]
        if not bands or rows.size < 2:
            continue
        bx0, bx1 = bands[0][0], bands[-1][1]
        by0, by1 = int(rows[0]), int(rows[-1]) + 1
        clipped = _clip_bbox_wh(arr, [rx0 + bx0, ry0 + by0, bx1 - bx0, by1 - by0])
        if clipped is None:
            continue
        density = float(mask[by0:by1, bx0:bx1].mean())
        conf = 0.55 if density >= 0.5 else 0.45
        return [{"bbox": clipped, "label": label, "confidence": conf}]
    return []


def locate_targets(img, camera, rule, vlm=None) -> list[dict]:
    """定位该规则在此机位照片下的目标，返回 ``[{"bbox":[x,y,w,h],"label","confidence"}]``。

    顺序与边界：
    1) 多目标规则（SH-001/002/003 等距/成对，DP-001/004 逐堆）先跑启发式分块：VLM 一次只给
       一个 bbox，无法支撑"中心点间距""逐堆计数"，故这类规则以启发式多目标为准；
       启发式拿不到目标时再退回 VLM 的单框。
    2) 其余规则（含整组规则）优先采用 VLM 返回的 bbox。
    3) 都没有 → 整组规则退化为前景包围盒；仍无 → 返回 ``[]``（不编造坐标）。
    """
    if img is None:
        return []
    arr = np.asarray(img)
    if arr.ndim < 2 or arr.size == 0:
        return []
    cam = normalize_camera(camera)
    label = str(getattr(rule, "title", None) or _rule_id(rule) or "目标")
    strategy = _strategy_for(rule)
    vlm_hit = _vlm_locate(vlm, img, rule, cam)

    if strategy in ("items", "blobs"):
        targets = _heuristic_targets(arr, cam, strategy, label)
        if targets:
            return targets

    if vlm_hit is not None:
        bbox, conf = vlm_hit
        return [{"bbox": bbox, "label": label, "confidence": round(conf, 3)}]

    if strategy == "group":
        return _group_target(arr, cam, label)
    return []


__all__ = [
    "TILE_COLS", "TILE_ROWS",
    "normalize_camera", "rules_for_camera", "regions_for_camera",
    "locate_targets", "target_px_ok",
]
