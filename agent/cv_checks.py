"""确定性 CV 判据（L1 层：离线、无网络、不 import vlm）。

契约：docs/prd/00-foundation/模块接口与实现约定.md §4（签名不得擅自修改；
      为实现「阈值全部由参数传入」，各函数在契约位置参数之后追加可选 `params`）。
判据口径：docs/prd/10-features/F02-挂装检查.md（HG-003/004/006）、
          F03-叠装检查.md（DP-002）、F05-鞋包配件检查.md（SH-003）。
阈值默认值镜像 agent/rules.yaml 的 meta.brand_params；本模块不在 import 期读任何文件。

所有函数统一返回：``{"verdict": str, "confidence": float, "metrics": dict}``

verdict / metrics["route_hint"] 口径（引擎据此装配三分离结果）：
- 几何量算得出 → 给几何结论；样本不足（``metrics["insufficient_samples"]`` 为 True）时
  保留几何结论但 confidence < 0.3，``route_hint="suspect"``（口径：F02「样本 < 4 → 疑似」）。
- 几何量根本算不出（区域无效 / 无线索）→ ``verdict == VERDICT_UNKNOWN``、``confidence == 0``、
  ``route_hint="retake"``，即「无法判断（T1）+ 补拍」，绝不是合规。
- 需要品牌参数而参数缺失（色序）→ ``verdict == VERDICT_UNKNOWN``、``route_hint="cannot_judge"``（T2）。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# ────────────────────────────── verdict 词表 ──────────────────────────────
VERDICT_UNKNOWN = "无法判断"
VERDICT_EVEN = "均匀"
VERDICT_UNEVEN = "不均匀"
VERDICT_VERTICAL = "垂直"
VERDICT_NOT_VERTICAL = "不垂直"
VERDICT_ALIGNED = "对齐"
VERDICT_MISALIGNED = "前沿错位"
VERDICT_NORMAL = "正常"
VERDICT_TOO_EMPTY = "大面积空挂"
VERDICT_TILTED = "倾斜"
VERDICT_LEVEL = "不倾斜"
VERDICT_COLOR_OK = "符合色序"
VERDICT_COLOR_BAD = "色序不符"

# agent/rules.yaml · meta.brand_params 的镜像（仅作默认值；调用方应通过 params 显式传入）
DEFAULTS = {
    "spacing_cv_max": 0.35,          # HG-003
    "shoes_spacing_cv_max": 0.30,    # SH-003
    "empty_hang_ratio_max": 0.30,    # HG-006
    "tilt_deg_max": 2.0,             # CS-004
    "alignment_residual_max": 0.06,  # DP-002
    "color_sequence": None,          # HG-005：无品牌参数 → 必须「无法判断」
}
DEFAULT_MIN_SAMPLES = 4              # HG-003 / HG-004 样本下限
DEFAULT_SHOES_MIN_SAMPLES = 3        # SH-003 样本下限
DEFAULT_VERTICAL_MAX_ANGLE_DEG = 8.0    # HG-004 threshold.max_angle_deg
DEFAULT_VERTICAL_MAX_OUTLIER_RATIO = 0.25
LOW_CONFIDENCE = 0.30                # 低于此置信度：引擎应转「疑似」而不是给结论


# ────────────────────────────── 通用工具 ──────────────────────────────
def _result(verdict: str, confidence: float, **metrics) -> dict:
    conf = float(min(1.0, max(0.0, confidence)))
    return {"verdict": verdict, "confidence": round(conf, 3), "metrics": metrics}


def _unknown(reason: str, route_hint: str = "retake", **metrics) -> dict:
    metrics.setdefault("reason", reason)
    metrics.setdefault("route_hint", route_hint)
    return _result(VERDICT_UNKNOWN, 0.0, **metrics)


def _get(params, *keys, default=None):
    """从 params 里按 key 顺序读一个数值型参数，读不到用 default。"""
    if isinstance(params, dict):
        for k in keys:
            if params.get(k) is not None:
                try:
                    return float(params[k])
                except (TypeError, ValueError):
                    continue
    return default


def _bgr(img) -> np.ndarray | None:
    if img is None:
        return None
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return None


def _gray(img) -> np.ndarray | None:
    bgr = _bgr(img)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _clip_bbox(img, bbox):
    """把 [x,y,w,h] 夹到图像范围内，返回 (x0,y0,x1,y1)；无效返回 None。"""
    if img is None or bbox is None:
        return None
    arr = np.asarray(img)
    if arr.ndim < 2:
        return None
    h_img, w_img = arr.shape[:2]
    try:
        vals = [float(v) for v in list(bbox)[:4]]
    except (TypeError, ValueError):
        return None
    if len(vals) < 4:
        return None
    x, y, w, h = vals
    x0, y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
    x1, y1 = min(w_img, int(math.ceil(x + w))), min(h_img, int(math.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def _smooth_1d(profile: np.ndarray, win: int | None = None) -> np.ndarray:
    if profile.size == 0:
        return profile
    win = max(3, int(win or max(3, profile.size * 0.01)))
    win = win if win % 2 == 1 else win + 1
    kernel = np.ones(win, np.float32) / float(win)
    return np.convolve(profile.astype(np.float32), kernel, mode="same")


def _segment_centroids(profile: np.ndarray, min_height: float, min_sep: int = 2):
    """把列投影里「连续高于阈值」的段各自压成一个加权质心。

    比取局部极大值稳：一条边缘在 |Sobel| 上常有 2–3 个并列峰，质心法天然只出一个位置。
    """
    pos: list[float] = []
    stren: list[float] = []
    n = int(profile.size)
    i = 0
    while i < n:
        if float(profile[i]) < min_height:
            i += 1
            continue
        j = i
        while j < n and float(profile[j]) >= min_height:
            j += 1
        seg = profile[i:j].astype(np.float64)
        idx = np.arange(i, j, dtype=np.float64)
        total = float(seg.sum())
        center = float((idx * seg).sum() / total) if total > 1e-9 else float(i)
        if pos and center - pos[-1] < max(1, min_sep):
            if float(seg.max()) > stren[-1]:
                pos[-1], stren[-1] = center, float(seg.max())
        else:
            pos.append(center)
            stren.append(float(seg.max()))
        i = j
    return pos, stren


def _pair_support(col_med: np.ndarray, a: float, b: float) -> float | None:
    """配对证据：两个边缘位置**之间**是否像一个独立物体。

    取该区间两侧同等宽度的邻域做对照：区间内部的列中位灰度只要明显不同于
    任一侧邻域，就说明这是一件「商品」而不是两条边界线夹着的背景。返回 1.0/0.0；
    区间太窄无法评估时返回 None。
    """
    n = int(col_med.size)
    lo, hi = int(math.ceil(a)) + 1, int(math.floor(b))
    width = hi - lo
    if width < 3:
        return None
    inside = float(np.median(col_med[lo:hi]))
    flank_values: list[float] = []
    for f_lo, f_hi in ((max(0, lo - width), lo), (hi, min(n, hi + width))):
        if f_hi - f_lo >= 2:
            flank_values.append(float(np.median(col_med[f_lo:f_hi])))
    if not flank_values:
        return None
    thr = max(15.0, 3.0 * float(np.std(col_med[lo:hi])) + 8.0)
    return 1.0 if max(abs(inside - f) for f in flank_values) > thr else 0.0


def _pair_item_centers(positions, col_med: np.ndarray | None = None,
                       ratio_max: float = 0.85, support_min: float = 0.5):
    """把「边缘位置序列」按 L/R 配对成「衣物中心序列」。

    每件衣物的左右轮廓在投影里是两条相距很近的边，取配对后中心点的间距才是真正
    要判的「挂装间距」。配对需要证据：两个位置之间要像一个物体（见 `_pair_support`），
    否则这对位置只是两条相邻的边界线（单线情形），此时应按边界位置直接算间距。
    返回 ``(中心点列表, 配对间距/中心间距 的比值, 前景支撑度)``；结构不成立返回 ``(None, None, None)``。
    """
    best = None
    n = len(positions)
    for parity in (0, 1):
        within: list[float] = []
        centers: list[float] = []
        supports: list[float] = []
        i = parity
        while i + 1 < n:
            a, b = float(positions[i]), float(positions[i + 1])
            within.append(b - a)
            centers.append((a + b) / 2.0)
            if col_med is not None:
                support = _pair_support(col_med, a, b)
                if support is not None:
                    supports.append(support)
            i += 2
        if len(centers) < 3 or not within:
            continue
        pitch = float(np.mean(np.diff(np.asarray(centers, np.float64))))
        if pitch <= 1e-6:
            continue
        ratio = float(np.mean(within)) / pitch
        support = float(np.mean(supports)) if supports else 1.0
        if support < support_min:
            continue
        if best is None or ratio < best[0]:
            best = (ratio, centers, support)
    if best is None or best[0] > ratio_max:
        return None, None, None
    return best[1], best[0], best[2]


def _fill_gaps(flags: np.ndarray, max_gap: int) -> np.ndarray:
    out = flags.copy()
    n = out.size
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        if 0 < i and j < n and (j - i) <= max_gap:
            out[i:j] = True
        i = j
    return out


def _drop_short_runs(flags: np.ndarray, min_len: int) -> np.ndarray:
    out = flags.copy()
    n = out.size
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        j = i
        while j < n and out[j]:
            j += 1
        if (j - i) < min_len:
            out[i:j] = False
        i = j
    return out


def _cv(values: np.ndarray) -> float:
    """变异系数 CV = σ/μ（μ 为 0 时视为无穷大，即「极不均匀」）。"""
    arr = np.asarray(values, np.float64)
    if arr.size == 0:
        return float("inf")
    mu = float(arr.mean())
    if mu <= 1e-9:
        return float("inf")
    return float(arr.std(ddof=0) / mu)


def _confidence_by_margin(value: float, threshold: float, n_samples: int,
                          base: float = 0.45, per_sample: float = 0.06,
                          cap: float = 0.9) -> float:
    """置信度：样本越多越高；越贴近阈值越低（对判据本身的不确定性诚实表达）。"""
    conf = min(cap, base + per_sample * max(0, n_samples))
    margin = abs(value - threshold) / max(abs(threshold), 1e-6)
    return conf * (0.72 + 0.28 * min(1.0, margin))


# ────────────────────────────── 1. 间距均匀性 ──────────────────────────────
def spacing_evenness(img, bbox, params: dict | None = None) -> dict:
    """挂装间距均匀性（HG-003）：垂直边缘列投影 → 挂点/分隔位置 → 间距 CV = σ/μ。

    只判「均匀性」不判绝对值：单张照片没有标尺，CM 级间距永远不可判（F02 要求 1）。
    样本（间距个数）< min_samples 时保留几何结论但把 confidence 压到 0.3 以下，
    并在 metrics 里标 insufficient_samples=True（应转疑似，而不是给结论）。

    两种位置口径（写在 metrics["mode"]）：
    - ``item_centers``：相邻两条轮廓属于同一件衣物（两条轮廓之间确实是一个物体，
      由 `_pair_support` 判定）→ 用「衣物中心」间距，即衣架挂点间距；
    - ``edge_positions``：每条轮廓本身就是一条分隔线 → 直接用轮廓位置间距。
    参数：``cv_max``(0.35) / ``min_samples``(4) / ``min_peak_ratio``(1.8) / ``pair_ratio_max``(0.85)。
    """
    cv_max = _get(params, "cv_max", "spacing_cv_max", default=DEFAULTS["spacing_cv_max"])
    min_samples = int(_get(params, "min_samples", default=DEFAULT_MIN_SAMPLES) or DEFAULT_MIN_SAMPLES)
    gray = _gray(img)
    box = _clip_bbox(img, bbox)
    if gray is None or box is None:
        return _unknown("区域无效或无可用图像")
    x0, y0, x1, y1 = box
    region = gray[y0:y1, x0:x1]
    width, height = x1 - x0, y1 - y0
    if width < 16 or height < 8:
        return _unknown(f"区域过小（{width}×{height}px），无法做列投影", region_px=[width, height])

    grad = np.abs(cv2.Sobel(region, cv2.CV_32F, 1, 0, ksize=3))
    prof = _smooth_1d(grad.sum(axis=0), max(3, int(round(width * 0.008))))
    min_peak_ratio = _get(params, "min_peak_ratio", default=1.8)
    if float(prof.max()) <= 1e-6 or float(prof.max()) < min_peak_ratio * max(float(prof.mean()), 1e-6):
        return _unknown("列投影没有可辨识的峰值（疑似空白/纯噪声区域），间距不可判",
                        region_px=[width, height], n_positions=0, n_gaps=0,
                        peak_ratio=round(float(prof.max()) / max(float(prof.mean()), 1e-6), 3))

    min_sep = max(2, int(round(width * 0.006)))
    pair_ratio_max = _get(params, "pair_ratio_max", default=0.85)
    min_height = max(float(prof.mean()) + 0.5 * float(prof.std()), 0.12 * float(prof.max()))
    positions, _ = _segment_centroids(prof, min_height, min_sep)
    if len(positions) < 2:
        return _unknown("未检出可用的挂点/衣物分隔位置", region_px=[width, height],
                        n_positions=len(positions), n_gaps=0)

    # 两条相邻轮廓常属于同一件衣物 → 先配对成"衣物中心"，用中心点间距判均匀性
    raw_gaps = np.diff(np.asarray(positions, np.float64))
    cv_edges = _cv(raw_gaps[raw_gaps > 0.5]) if int((raw_gaps > 0.5).sum()) else float("inf")
    col_med = np.median(region, axis=0).astype(np.float32)
    centers, pair_ratio, pair_support = _pair_item_centers(positions, col_med, pair_ratio_max)
    if centers is not None and len(centers) >= 3:
        mode = "item_centers"
        gaps = np.diff(np.asarray(centers, np.float64))
    else:
        mode = "edge_positions"
        pair_ratio = None
        pair_support = None
        gaps = raw_gaps
    gaps = gaps[gaps > 0.5]
    n_gaps = int(gaps.size)
    if n_gaps < 1:
        return _unknown("分隔位置不足，无法形成间距序列", region_px=[width, height],
                        n_positions=len(positions), n_gaps=0)

    mean_gap = float(gaps.mean())
    cv = _cv(gaps)
    insufficient = n_gaps < min_samples
    verdict = VERDICT_UNEVEN if cv > cv_max else VERDICT_EVEN
    conf = _confidence_by_margin(cv, cv_max, n_gaps)
    if insufficient:
        conf = min(conf, 0.28)
    return _result(
        verdict, conf,
        region_px=[width, height], n_positions=len(positions), n_gaps=n_gaps,
        mode=mode, pair_ratio=None if pair_ratio is None else round(float(pair_ratio), 3),
        pair_foreground_support=None if pair_support is None else round(float(pair_support), 3),
        gaps_px=[round(float(g), 1) for g in gaps], mean_gap_px=round(mean_gap, 1),
        cv=round(cv, 4), cv_raw_edges=round(cv_edges, 4) if np.isfinite(cv_edges) else None,
        cv_max=cv_max, min_samples=min_samples,
        insufficient_samples=insufficient,
        route_hint="suspect" if insufficient else "conclusion",
    )


# ────────────────────────────── 2. 衣物自然垂直 ──────────────────────────────
def verticality(img, bbox, params: dict | None = None) -> dict:
    """衣物自然垂直（HG-004）：Hough 找近垂直长直线，统计偏角（偏离竖直的度数）。

    超过 max_angle_deg 的样本占比 > max_outlier_ratio 判「不垂直」。
    """
    max_angle = _get(params, "max_angle_deg", default=DEFAULT_VERTICAL_MAX_ANGLE_DEG)
    max_ratio = _get(params, "max_outlier_ratio", default=DEFAULT_VERTICAL_MAX_OUTLIER_RATIO)
    min_len_ratio = _get(params, "min_line_len_ratio", default=0.25)
    gray = _gray(img)
    box = _clip_bbox(img, bbox)
    if gray is None or box is None:
        return _unknown("区域无效或无可用图像")
    x0, y0, x1, y1 = box
    region = gray[y0:y1, x0:x1]
    width, height = x1 - x0, y1 - y0
    if width < 8 or height < 24:
        return _unknown(f"区域过小（{width}×{height}px），无法拟合垂线", region_px=[width, height])

    min_len = max(20, int(round(min_len_ratio * height)))
    edges = cv2.Canny(region, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 720, threshold=max(20, min_len // 4),
                            minLineLength=min_len, maxLineGap=max(4, int(round(0.02 * width))))
    angles: list[float] = []
    if lines is not None:
        for seg in np.asarray(lines).reshape(-1, 4):
            lx1, ly1, lx2, ly2 = (float(v) for v in seg)
            dx, dy = lx2 - lx1, ly2 - ly1
            if abs(dy) < abs(dx):        # 近水平线不是「垂直度」的样本
                continue
            if dy < 0:
                dx, dy = -dx, -dy
            angles.append(math.degrees(math.atan2(dx, dy)))

    n = len(angles)
    if n == 0:
        return _unknown("未检出近垂直长直线（衣物轮廓不清或区域无效）",
                        region_px=[width, height], n_lines=0, min_line_len_px=min_len,
                        insufficient_samples=True)

    arr = np.asarray(angles, np.float64)
    outlier_ratio = float(np.mean(np.abs(arr) > max_angle))
    verdict = VERDICT_NOT_VERTICAL if outlier_ratio > max_ratio else VERDICT_VERTICAL
    insufficient = n < 2        # 单件衣物只给出两侧轮廓 = 2 条线，仍可判；1 条不足
    conf = _confidence_by_margin(outlier_ratio, max_ratio, n, base=0.40, per_sample=0.05)
    if insufficient:
        conf = min(conf, 0.28)
    return _result(
        verdict, conf,
        region_px=[width, height], n_lines=n, min_line_len_px=min_len,
        median_dev_deg=round(float(np.median(arr)), 2),
        max_abs_dev_deg=round(float(np.abs(arr).max()), 2),
        worst_dev_deg=round(float(arr[int(np.argmax(np.abs(arr)))]), 2),
        outlier_ratio=round(outlier_ratio, 3),
        max_angle_deg=max_angle, max_outlier_ratio=max_ratio,
        insufficient_samples=insufficient,
        route_hint="suspect" if insufficient else "conclusion",
    )


# ────────────────────────────── 3. 前沿对齐 ──────────────────────────────
def edge_alignment(img, bbox, params: dict | None = None) -> dict:
    """叠装前沿对齐（DP-002）：检出各层前缘水平线 → 端点拟合直线 → 残差 / 区域宽度。

    残差用「端点相对拟合直线的 RMS 偏差 / 区域宽度」，可容忍整体透视倾斜，
    只惩罚层与层之间的错位。
    """
    residual_max = _get(params, "residual_max", "alignment_residual_max",
                        default=DEFAULTS["alignment_residual_max"])
    min_edges = int(_get(params, "min_edges", default=3) or 3)
    min_extent_ratio = _get(params, "min_edge_extent_ratio", default=0.15)
    gray = _gray(img)
    box = _clip_bbox(img, bbox)
    if gray is None or box is None:
        return _unknown("区域无效或无可用图像")
    x0, y0, x1, y1 = box
    region = gray[y0:y1, x0:x1]
    width, height = x1 - x0, y1 - y0
    if width < 20 or height < 20:
        return _unknown(f"区域过小（{width}×{height}px），无法检测前缘", region_px=[width, height])

    gy = np.abs(cv2.Sobel(region, cv2.CV_32F, 0, 1, ksize=3))
    rows = _smooth_1d(gy.sum(axis=1), max(3, int(round(height * 0.01))))
    min_row_peak_ratio = _get(params, "min_row_peak_ratio", default=1.8)
    row_peak_ratio = float(rows.max()) / max(float(rows.mean()), 1e-6)
    if row_peak_ratio < min_row_peak_ratio:
        return _unknown("水平边响应没有可辨识的前缘（疑似空白/纯噪声区域），对齐不可判",
                        region_px=[width, height], n_edges=0, min_edges=min_edges,
                        row_peak_ratio=round(row_peak_ratio, 3),
                        insufficient_samples=True, route_hint="retake")
    row_thr = max(float(rows.mean()) + 0.5 * float(rows.std()), 0.25 * float(rows.max()))
    strong = rows >= row_thr

    # 把相邻的强行并成一条「前缘线」（同一条边在 Sobel 上占 2–3 行）
    row_gap = max(1, int(round(height * 0.01)))
    clusters: list[list[int]] = []
    for r in np.where(strong)[0]:
        r = int(r)
        if clusters and (r - clusters[-1][1]) <= row_gap:
            clusters[-1][1] = r
        else:
            clusters.append([r, r])

    edges: list[tuple[float, float, float]] = []
    for start, end in clusters:
        band = gy[start:end + 1]
        row_prof = band.max(axis=0)          # 用整条带的列向投影，避免选到弱响应行
        col_thr = 0.3 * float(row_prof.max())
        xs = np.where(row_prof >= col_thr)[0]
        if xs.size < 2:
            continue
        left = float(np.percentile(xs, 2))
        right = float(np.percentile(xs, 98))
        if (right - left) >= min_extent_ratio * width:
            edges.append(((start + end) / 2.0, left, right))

    n = len(edges)
    if n < min_edges:
        return _unknown(f"可用前缘线不足（{n} < {min_edges}），无法判断对齐",
                        region_px=[width, height], n_edges=n, min_edges=min_edges,
                        insufficient_samples=True, route_hint="retake")

    ys = np.asarray([e[0] for e in edges], np.float64)
    lefts = np.asarray([e[1] for e in edges], np.float64)
    rights = np.asarray([e[2] for e in edges], np.float64)

    def _residual_ratio(vals: np.ndarray) -> float:
        if float(np.ptp(ys)) < 1e-6:
            return 0.0
        fit = np.polyval(np.polyfit(ys, vals, 1), ys)
        return float(np.sqrt(np.mean((vals - fit) ** 2)) / width)

    left_res = _residual_ratio(lefts)
    right_res = _residual_ratio(rights)
    ratio = max(left_res, right_res)
    verdict = VERDICT_MISALIGNED if ratio > residual_max else VERDICT_ALIGNED
    conf = _confidence_by_margin(ratio, residual_max, n)
    return _result(
        verdict, conf,
        region_px=[width, height], n_edges=n, min_edges=min_edges,
        residual_ratio=round(ratio, 5),
        left_residual_ratio=round(left_res, 5), right_residual_ratio=round(right_res, 5),
        residual_max=residual_max,
        row_peak_ratio=round(row_peak_ratio, 3), max_row_peak_ratio=min_row_peak_ratio,
        edge_rows=[round(e[0], 1) for e in edges],
        edge_left_px=[round(e[1], 1) for e in edges],
        edge_right_px=[round(e[2], 1) for e in edges],
        insufficient_samples=False, route_hint="conclusion",
    )


# ────────────────────────────── 4. 空挂比例 ──────────────────────────────
def hanging_occupancy(img, bbox, params: dict | None = None) -> dict:
    """空挂比例（HG-006）：挂杆下「有衣物」的横向占用宽度 / 挂杆可见长度。

    背景取挂杆以上的墙面中位灰度；占用判据 = 列中位灰度偏离背景 或 列内有明显竖向纹理。
    """
    empty_max = _get(params, "empty_ratio_max", "empty_hang_ratio_max",
                     default=DEFAULTS["empty_hang_ratio_max"])
    min_rod_px = int(_get(params, "min_rod_px", default=200) or 200)
    gray = _gray(img)
    box = _clip_bbox(img, bbox)
    if gray is None or box is None:
        return _unknown("区域无效或无可用图像")
    x0, y0, x1, y1 = box
    region = gray[y0:y1, x0:x1]
    width, height = x1 - x0, y1 - y0
    if width < min_rod_px:
        return _unknown(f"挂杆可见长度仅 {width}px < {min_rod_px}px，占用比例不可判",
                        rod_px=width, min_rod_px=min_rod_px, insufficient_samples=True,
                        route_hint="retake")
    if height < 24:
        return _unknown(f"区域过小（{width}×{height}px），无法估计占用", region_px=[width, height])

    rod_y = _rod_row(region)
    if rod_y is not None and rod_y > 0.05 * height:
        top = int(round(rod_y + max(2, 0.02 * height)))
    else:
        top = int(round(0.10 * height))
    top = max(1, min(top, height - 4))

    if rod_y is not None and rod_y >= 3:
        bg_src = region[:max(2, int(rod_y) - 1), :]
    else:
        pad = max(2, int(0.03 * min(height, width)))
        bg_src = np.concatenate([region[:pad].ravel(), region[-pad:].ravel(),
                                 region[:, :pad].ravel(), region[:, -pad:].ravel()])
    bg = float(np.median(bg_src))

    sub = region[top:, :].astype(np.float32)
    col_med = np.median(sub, axis=0)
    col_tex = sub.std(axis=0)
    diff = np.abs(col_med - bg)
    # 阈值以「背景自身的噪声」为基准，而不是以区域内差异的分位数（否则满挂时会自我否定）
    bg_noise = float(np.std(bg_src.astype(np.float32)))
    diff_thr = max(_get(params, "min_diff_gray", default=18.0), 3.0 * bg_noise + 8.0)
    tex_thr = max(_get(params, "min_texture", default=10.0), 3.0 * bg_noise + 6.0)
    occupied = (diff > diff_thr) | (col_tex > tex_thr)
    occupied = _fill_gaps(occupied, max(1, int(round(0.02 * width))))
    occupied = _drop_short_runs(occupied, max(3, int(round(0.02 * width))))

    occupied_ratio = float(occupied.mean())
    empty_ratio = 1.0 - occupied_ratio
    if rod_y is None and occupied_ratio <= 1e-6:
        return _unknown("既未检出挂杆也未检出衣物占用，疑似非挂装区域，空挂比例不可判",
                        rod_px=width, min_rod_px=min_rod_px, region_px=[width, height],
                        occupied_ratio=0.0, empty_ratio=1.0,
                        insufficient_samples=True, route_hint="retake")
    verdict = VERDICT_TOO_EMPTY if empty_ratio > empty_max else VERDICT_NORMAL
    conf = _confidence_by_margin(empty_ratio, empty_max, int(round(width / 40.0)))
    return _result(
        verdict, conf,
        region_px=[width, height], rod_px=width, min_rod_px=min_rod_px,
        rod_row_y=None if rod_y is None else round(float(rod_y), 1),
        occupied_ratio=round(occupied_ratio, 4), empty_ratio=round(empty_ratio, 4),
        empty_ratio_max=empty_max, background_gray=round(bg, 1),
        background_noise=round(bg_noise, 2),
        diff_threshold=round(diff_thr, 1), texture_threshold=round(tex_thr, 1),
        occupied_px=int(round(occupied_ratio * width)),
        insufficient_samples=False, route_hint="conclusion",
    )


def _rod_row(region: np.ndarray, min_len_ratio: float = 0.5) -> float | None:
    """在区域上半部找最强的近水平长直线（挂杆），返回其 y；找不到返回 None。"""
    height, width = region.shape[:2]
    edges = cv2.Canny(region, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 720, threshold=max(30, int(0.2 * width)),
                            minLineLength=max(20, int(min_len_ratio * width)),
                            maxLineGap=max(4, int(round(0.02 * width))))
    best: float | None = None
    if lines is None:
        return None
    for lx1, ly1, lx2, ly2 in np.asarray(lines).reshape(-1, 4):
        if abs(float(lx2) - float(lx1)) < 1.0:
            continue
        ang = abs(math.degrees(math.atan2(float(ly2) - float(ly1), float(lx2) - float(lx1))))
        ang = min(ang, 180.0 - ang)
        if ang > 15.0:
            continue
        yc = (float(ly1) + float(ly2)) / 2.0
        if yc > 0.6 * height:
            continue
        if best is None or yc < best:
            best = yc
    return best


# ────────────────────────────── 5. 倾斜 ──────────────────────────────
def tilt_angles(img, bbox=None, params: dict | None = None) -> dict:
    """货架/层板/挂杆倾斜（CS-004）：长度 ≥ min_line_len_ratio×区域宽 的近水平长直线角度统计。

    无可用长直线时返回 verdict="无法判断"、confidence=0（正确行为，不是失败）。
    """
    max_deg = _get(params, "max_deg", "tilt_deg_max", default=DEFAULTS["tilt_deg_max"])
    min_ratio = _get(params, "min_line_len_ratio", default=0.25)
    gray = _gray(img)
    if gray is None:
        return _unknown("无可用图像")
    if bbox is None:
        region = gray
        x0 = y0 = 0
    else:
        box = _clip_bbox(img, bbox)
        if box is None:
            return _unknown("区域无效或无可用图像")
        x0, y0, x1, y1 = box
        region = gray[y0:y1, x0:x1]
    height, width = region.shape[:2]
    if width < 20 or height < 8:
        return _unknown(f"区域过小（{width}×{height}px），无法检出长直线", region_px=[width, height])

    min_len = max(20, int(round(min_ratio * width)))
    edges = cv2.Canny(region, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 720, threshold=max(30, int(round(0.15 * min_len))),
                            minLineLength=min_len, maxLineGap=max(4, int(round(0.02 * width))))
    angles: list[float] = []
    if lines is not None:
        for lx1, ly1, lx2, ly2 in np.asarray(lines).reshape(-1, 4):
            dx, dy = float(lx2) - float(lx1), float(ly2) - float(ly1)
            if abs(dx) < 1e-6:
                continue
            deg = math.degrees(math.atan2(dy, dx))
            if deg > 90.0:
                deg -= 180.0
            elif deg < -90.0:
                deg += 180.0
            if abs(deg) <= 20.0:      # 只要「近水平」的长直线
                angles.append(deg)

    n = len(angles)
    if n == 0:
        return _result(VERDICT_UNKNOWN, 0.0,
                       region_px=[width, height], n_lines=0, min_line_len_px=min_len,
                       median_deg=None, max_dev_deg=None, deviation_deg=None,
                       max_deg=max_deg, min_line_len_ratio=min_ratio,
                       insufficient_lines=True, insufficient_samples=True,
                       reason="未检出可用于判定倾斜的近水平长直线", route_hint="retake")

    arr = np.asarray(angles, np.float64)
    idx = int(np.argmax(np.abs(arr)))
    max_dev = float(np.abs(arr[idx]))
    verdict = VERDICT_TILTED if max_dev > max_deg else VERDICT_LEVEL
    conf = _confidence_by_margin(max_dev, max_deg, n, base=0.45, per_sample=0.05)
    return _result(
        verdict, conf,
        region_px=[width, height], region_origin=[x0, y0], n_lines=n, min_line_len_px=min_len,
        median_deg=round(float(np.median(arr)), 2),
        max_dev_deg=round(max_dev, 2),
        deviation_deg=round(float(arr[idx]), 2),
        angles_deg=[round(float(a), 2) for a in arr[:20]],
        max_deg=max_deg, min_line_len_ratio=min_ratio,
        insufficient_lines=False, insufficient_samples=False, route_hint="conclusion",
    )


# ────────────────────────────── 6. 目标中心点等距性 ──────────────────────────────
def even_spacing_of_points(points, params: dict | None = None) -> dict:
    """目标中心点等距性（SH-003）：中心点间距变异系数 CV = σ/μ。

    点 < 3 个（间距 < 2 个）时置信度压到 0.3 以下 → 引擎应转疑似（F05 要求 3）。
    """
    cv_max = _get(params, "cv_max", "shoes_spacing_cv_max", "spacing_cv_max",
                  default=DEFAULTS["shoes_spacing_cv_max"])
    min_samples = int(_get(params, "min_samples", default=DEFAULT_SHOES_MIN_SAMPLES) or 3)
    pts: list[tuple[float, float]] = []
    for p in points or []:
        try:
            pts.append((float(p[0]), float(p[1])))
        except (TypeError, ValueError, IndexError):
            continue
    n = len(pts)
    if n < 2:
        return _result(VERDICT_UNKNOWN, 0.0, n_points=n, n_gaps=0, cv=None, cv_max=cv_max,
                       min_samples=min_samples, insufficient_samples=True,
                       reason=f"可用目标中心点仅 {n} 个", route_hint="suspect")
    xs = np.asarray([p[0] for p in pts], np.float64)
    ys = np.asarray([p[1] for p in pts], np.float64)
    if float(np.ptp(xs)) >= float(np.ptp(ys)):
        coord = np.sort(xs)
        axis = "x"
    else:
        coord = np.sort(ys)
        axis = "y"
    gaps = np.diff(coord)
    gaps = gaps[gaps > 0]
    n_gaps = int(gaps.size)
    if n_gaps < 1:
        return _result(VERDICT_UNKNOWN, 0.0, n_points=n, n_gaps=0, cv=None, cv_max=cv_max,
                       min_samples=min_samples, insufficient_samples=True,
                       reason="中心点重合，无法形成间距序列", route_hint="suspect")
    mean_gap = float(gaps.mean())
    cv = _cv(gaps)
    insufficient = n_gaps < min_samples
    verdict = VERDICT_UNEVEN if cv > cv_max else VERDICT_EVEN
    conf = _confidence_by_margin(cv, cv_max, n_gaps)
    if insufficient:
        conf = min(conf, 0.28)
    return _result(
        verdict, conf,
        n_points=n, n_gaps=n_gaps, axis=axis,
        gaps_px=[round(float(g), 1) for g in gaps], mean_gap_px=round(mean_gap, 1),
        cv=round(cv, 4), cv_max=cv_max, min_samples=min_samples,
        insufficient_samples=insufficient,
        route_hint="suspect" if insufficient else "conclusion",
    )


# ────────────────────────────── 7. 色序 ──────────────────────────────
_COLOR_MODES = (
    (("由浅至深", "浅至深", "浅到深", "浅→深", "由浅到深"), "value", -1),
    (("由深至浅", "深至浅", "深到浅", "深→浅", "由深到浅"), "value", 1),
    (("由暖至冷", "暖至冷", "暖到冷", "暖→冷"), "hue", 1),
    (("由冷至暖", "冷至暖", "冷到暖", "冷→暖"), "hue", -1),
)


def _rankdata(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, np.float64)
    ranks[order] = np.arange(arr.size, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < arr.size:
        j = i
        while j + 1 < arr.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = _rankdata(a)
    rb = _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    if denom <= 1e-12:
        return 0.0
    return float((ra * rb).sum() / denom)


def _dominant_color(bgr_region: np.ndarray) -> tuple[float, float, float | None]:
    """返回 (明度 V 中位数, 饱和度 S 中位数, 主色相 H 中位数 / 无饱和像素时为 None)。"""
    hsv = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    v_med = float(np.median(v))
    s_med = float(np.median(s))
    mask = s > 60
    hue = float(np.median(h[mask])) if int(mask.sum()) >= max(8, h.size // 20) else None
    return v_med, s_med, hue


def color_sequence(img, boxes, params: dict | None = None) -> dict:
    """色序（HG-005）：按 box 顺序取主色，判断色相/明度序列是否单调。

    **无品牌色阶参数（color_sequence 为空）时必须返回 verdict="无法判断"**：无参数不许猜。
    params 可以是 {"color_sequence": "由浅至深"} 这样的 dict，也可以直接给字符串。
    """
    if isinstance(params, str):
        seq = params
        params = None
    else:
        seq = None
        if isinstance(params, dict):
            seq = params.get("color_sequence") or params.get("sequence")
    if not isinstance(seq, str) or not seq.strip():
        return _result(VERDICT_UNKNOWN, 0.0,
                       color_sequence=None, n_boxes=0,
                       reason="缺少品牌色阶参数 color_sequence，色序不可判",
                       route_hint="cannot_judge")

    mode, expected_sign = None, 1
    for keys, m, sign in _COLOR_MODES:
        if any(k in seq for k in keys):
            mode, expected_sign = m, sign
            break
    if mode is None:
        return _result(VERDICT_UNKNOWN, 0.0,
                       color_sequence=seq, n_boxes=0,
                       reason=f"品牌色阶口径「{seq}」无法映射为可计算的单调方向",
                       route_hint="cannot_judge")

    bgr = _bgr(img)
    colors: list[tuple[float, float, float | None]] = []
    used_boxes: list[list[int]] = []
    if bgr is not None:
        for b in boxes or []:
            box = _clip_bbox(bgr, b)
            if box is None:
                continue
            bx0, by0, bx1, by1 = box
            colors.append(_dominant_color(bgr[by0:by1, bx0:bx1]))
            used_boxes.append([bx0, by0, bx1 - bx0, by1 - by0])
    n = len(colors)
    if n < 2:
        return _result(VERDICT_UNKNOWN, 0.0,
                       color_sequence=seq, direction=mode, n_boxes=n,
                       reason=f"可用色样仅 {n} 个（需 ≥2）",
                       insufficient_samples=True, route_hint="suspect")

    values = np.asarray([c[0] for c in colors], np.float64)
    hues = [c[2] for c in colors]
    if mode == "hue":
        if any(hh is None for hh in hues):
            return _result(VERDICT_UNKNOWN, 0.0,
                           color_sequence=seq, direction=mode, n_boxes=n,
                           values_v=[round(v, 1) for v in values],
                           reason="部分商品无饱和主色，色相序不可判",
                           insufficient_samples=True, route_hint="suspect")
        criterion = np.asarray([float(hh) for hh in hues], np.float64)
    else:
        criterion = values

    idx = np.arange(n, dtype=np.float64)
    rho = _spearman(idx, criterion)
    agree = rho * expected_sign
    if agree >= 0.8:
        verdict, conf = VERDICT_COLOR_OK, min(0.9, 0.45 + 0.45 * abs(rho))
        weak = False
    elif agree <= -0.8:
        verdict, conf = VERDICT_COLOR_BAD, min(0.9, 0.45 + 0.45 * abs(rho))
        weak = False
    else:
        verdict, conf, weak = VERDICT_UNKNOWN, min(0.28, 0.2 + 0.1 * abs(rho)), True
    return _result(
        verdict, conf,
        color_sequence=seq, direction=mode, expected_sign=expected_sign,
        n_boxes=n, spearman=round(rho, 3), agreement=round(agree, 3),
        values_v=[round(v, 1) for v in values],
        hues=[None if hh is None else round(float(hh), 1) for hh in hues],
        saturations=[round(c[1], 1) for c in colors],
        boxes=used_boxes, weak_correlation=weak,
        insufficient_samples=False,
        route_hint="suspect" if weak else "conclusion",
    )


__all__ = [
    "DEFAULTS", "LOW_CONFIDENCE",
    "VERDICT_UNKNOWN", "VERDICT_EVEN", "VERDICT_UNEVEN", "VERDICT_VERTICAL",
    "VERDICT_NOT_VERTICAL", "VERDICT_ALIGNED", "VERDICT_MISALIGNED", "VERDICT_NORMAL",
    "VERDICT_TOO_EMPTY", "VERDICT_TILTED", "VERDICT_LEVEL",
    "VERDICT_COLOR_OK", "VERDICT_COLOR_BAD",
    "spacing_evenness", "verticality", "edge_alignment", "hanging_occupancy",
    "tilt_angles", "even_spacing_of_points", "color_sequence",
]
