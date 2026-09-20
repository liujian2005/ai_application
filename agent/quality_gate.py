"""照片有效性门控（F01 · PH-001~PH-004）：区域级可判性 + 目标级质量 + 感知哈希去重。

- L1 层，纯 CV、离线：import 时不读 `.env`、不建网络连接、不做任何 IO。
- 判定粒度是 **tile（6×4 = 24 块）**，不是整图一个分：同一张照片不同区域可判性不同。
- `status_for_bbox` 提供"目标级质量"：一条规则已有目标 bbox 时，用它所在区域的
  最差状态，而不是"全图最好的一块"。
- 反作弊：`dhash` / `hamming` 供上层对同批次照片判重（汉明距离 < 5 视为重复）。
- 中文标注只能用 PIL + 中文字体（`cv2.putText` 画不了中文，会输出 `?` 乱码）；
  找不到中文字体时降级为纯 ASCII 英文标签，绝不留 `?`。

阈值口径与实测标定见 docs/prd/10-features/F01-照片有效性门控.md；
阈值可被 `th` 覆盖（见 `DEFAULT_TH`），机位相关的默认区域集合由 detect.regions_for_camera 提供。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .contract import PhotoQuality, Tile

TILE_COLS, TILE_ROWS = 6, 4
TILE_COUNT = TILE_COLS * TILE_ROWS

# 默认阈值：先用通用经验值 + 4 张真实门店照片标定（`.research/quality_gate_probe.py`），
# 正式投产必须在自建标注集上重新标定。
DEFAULT_TH: dict[str, float] = {
    "blur_fail": 60.0,          # Laplacian 方差 < 60 → 模糊（fail）
    "blur_warn": 140.0,         # < 140 → 略糊（warn）
    "dark_fail": 45.0,          # L 均值 < 45 → 过暗
    "dark_warn": 70.0,          # < 70 → 偏暗
    "bright_fail": 225.0,       # L 均值 > 225 → 过曝（**辅助判据**，见下）
    "under_ratio_fail": 0.50,   # 欠曝像素(L<25)占比 > 0.5 → 过暗
    "over_ratio_fail": 0.40,    # 过曝像素(L>245)占比 > 0.4 → 过曝（**辅助判据**）
    # 过曝**主判据**＝高光溢出：暗底图整体调亮推不到 bright_fail，只能看溢出像素。
    # 取值由 eval/synth 合成退化集标定（docs/output/阈值标定报告.md §过曝判据改造）：
    # 「专项召回 100% 且不新拦合法照片」的平台里取中点，warn 取 fail 的一半。
    "highlight_fail": 0.10,        # L ≥ 245（硬溢出）像素占比 > 0.10 → 过曝
    "highlight_warn": 0.05,        # > 0.05 → 高光溢出（警告档）
    "highlight_flat_fail": 0.08,   # L ≥ 225 且 3×3 邻域局部标准差 < 6（死白区）占比 > 0.08 → 过曝
    "highlight_flat_warn": 0.04,   # > 0.04 → 高光溢出（警告档）
    "contrast_fail": 15.0,      # L 标准差 < 15 → 无细节（遮挡/纯色/失焦）
    "contrast_warn": 25.0,      # < 25 → 低对比
}

UNDER_PX = 25      # 欠曝像素阈值（LAB 的 L 通道，0-255）
OVER_PX = 245      # 过曝像素阈值（旧 `over_ratio` 用严格 `>`，口径保持不动）
HIGHLIGHT_PX = 245  # 高光溢出（硬溢出）像素阈值：`highlight_ratio` 用 `≥`（新判据口径）
FLAT_PX = 225       # 死白区候选像素阈值：L ≥ 225
FLAT_STD_MAX = 6.0  # 3×3 邻域局部标准差 < 6 → 该像素所在邻域已失去纹理

# 24 块的位置名：纵向 4 档（TILE_ROWS）× 横向 6 档（TILE_COLS），组合后两两不重复，
# 形如「上左」「中上中右」「下最右」。横向 6 档是 4 档命名（左/中左/中右/右）的加细。
_VERTICAL_NAMES = ("上", "中上", "中下", "下")
_HORIZONTAL_NAMES = ("左", "中左", "中", "中右", "右", "最右")

# tile.key 采用 0 基（r0c0 … r3c5）：《模块接口与实现约定》§5 明确"（r0c0 形式）"，
# 且 detect.regions_for_camera 用同一套键做机位 → tile 的行列索引。
# 注意：前端 24 块热力小图把 key 映射成 CSS grid 的行列号，CSS 网格线从 1 开始，
# 因此前端渲染时需要 +1（`grid-row: Number(m[1]) + 1`）。
_KEY_BASE = 0

STATUS_RANK = {"ok": 2, "warn": 1, "fail": 0}

# 标注配色（RGB）：正常=绿 / 警告=黄 / 不达标=红
STATUS_COLOR_RGB = {"ok": (24, 128, 56), "warn": (232, 160, 0), "fail": (217, 48, 37)}

# 中文字体缺失时的降级标签（纯 ASCII，避免 `?` 乱码）
STATUS_LABEL_EN = {"ok": "OK", "warn": "WARN", "fail": "BAD"}
STATUS_LABEL_CN = {"ok": "正常", "warn": "警告", "fail": "不达标"}
REASON_EN = {
    "模糊": "blurry",
    "略糊": "soft",
    "过暗": "too-dark",
    "偏暗": "dim",
    "过曝": "overexposed",
    "高光溢出": "highlight-clipped",
    "无细节": "no-detail",
    "低对比": "low-contrast",
}


def tile_key(row: int, col: int) -> str:
    """tile 的位置键，形如 r0c0（0 基，行在前列在后）。"""
    return f"r{row + _KEY_BASE}c{col + _KEY_BASE}"


def tile_region(row: int, col: int) -> str:
    """tile 的中文位置名，如「中上中右」= 纵向中上 × 横向中右。"""
    vert = _VERTICAL_NAMES[min(row, len(_VERTICAL_NAMES) - 1)]
    horz = _HORIZONTAL_NAMES[min(col, len(_HORIZONTAL_NAMES) - 1)]
    return f"{vert}{horz}"


def _worse(a: str, b: str) -> str:
    """返回两个状态中较差的一个。"""
    return a if STATUS_RANK.get(a, 0) <= STATUS_RANK.get(b, 0) else b


def _as_bgr(img: np.ndarray) -> np.ndarray:
    """统一成 3 通道 BGR uint8；灰度/RGBA/float 都能吃。"""
    if img is None:
        raise ValueError("图像为空：无法做质量门控")
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"不支持的图像形状：{arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def merge_thresholds(th: dict | None = None) -> dict[str, float]:
    """`DEFAULT_TH` 与调用方覆盖合并（只认已知键，未知键忽略）。"""
    merged = dict(DEFAULT_TH)
    for key, value in (th or {}).items():
        if key in merged:
            merged[key] = float(value)
    return merged


def _edges(length: int, parts: int) -> list[int]:
    """把 0..length 切成 parts 段且首尾对齐；极小图也保证每段至少 1px。"""
    step = length / parts
    edges = [int(round(i * step)) for i in range(parts + 1)]
    edges[0] = 0
    edges[-1] = length
    for i in range(1, parts + 1):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1
    return edges


def _tile_metrics(tile_bgr: np.ndarray) -> dict[str, float]:
    """单块指标：blur 用 BGR 三通道 Laplacian 方差，亮度类指标在 LAB 的 L 通道上算。

    过曝看两个「高光溢出」指标（主判据）：

    - `highlight_ratio`：L ≥ 245（硬溢出）的像素占比；
    - `highlight_flat_ratio`：L ≥ 225 且 3×3 邻域局部标准差 < 6（溢出且失去纹理，
      即「死白区」）的像素占比 —— 它把「亮但还有纹理」与「亮成一片白」区分开，
      代价是白墙/白灯箱这类**天然就没纹理的亮区**也会被算进来（口径选择，见标定报告 §11.6）。

    局部标准差用 boxFilter 算 E[x²]−E[x]²（3×3 均匀邻域），比逐像素滑窗快几个数量级。
    """
    lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0].astype(np.float64)
    lum32 = lum.astype(np.float32)
    mean32 = cv2.boxFilter(lum32, -1, (3, 3), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    sq32 = cv2.boxFilter(lum32 * lum32, -1, (3, 3), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    local_std = np.sqrt(np.maximum(sq32 - mean32 * mean32, 0.0))
    flat = (lum >= FLAT_PX) & (local_std < FLAT_STD_MAX)
    return {
        "blur": round(float(cv2.Laplacian(tile_bgr, cv2.CV_64F).var()), 1),
        "mean_lum": round(float(lum.mean()), 1),
        "contrast": round(float(lum.std()), 1),
        "under_ratio": round(float((lum < UNDER_PX).mean()), 3),
        "over_ratio": round(float((lum > OVER_PX).mean()), 3),
        "highlight_ratio": round(float((lum >= HIGHLIGHT_PX).mean()), 3),
        "highlight_flat_ratio": round(float(flat.mean()), 3),
    }


def _verdict(metrics: dict[str, float], th: dict[str, float]) -> tuple[str, list[str]]:
    """指标 → (状态, 中文原因)。原因取自 PH-001(模糊) / PH-002(明暗) / PH-003(无细节)。

    过曝以**高光溢出**为主判据（`highlight_ratio` / `highlight_flat_ratio`），
    `mean_lum` 与 `over_ratio` 保留为辅助判据（暗底图的过曝推不到 `bright_fail`，
    实测见 docs/output/阈值标定报告.md §过曝判据改造）。
    """
    status, reasons = "ok", []
    if metrics["blur"] < th["blur_fail"]:
        status, _ = _worse(status, "fail"), reasons.append("模糊")
    elif metrics["blur"] < th["blur_warn"]:
        status, _ = _worse(status, "warn"), reasons.append("略糊")
    if metrics["mean_lum"] < th["dark_fail"] or metrics["under_ratio"] > th["under_ratio_fail"]:
        status, _ = _worse(status, "fail"), reasons.append("过暗")
    elif metrics["mean_lum"] < th["dark_warn"]:
        status, _ = _worse(status, "warn"), reasons.append("偏暗")
    if (
        metrics["highlight_ratio"] > th["highlight_fail"]
        or metrics["highlight_flat_ratio"] > th["highlight_flat_fail"]
        or metrics["mean_lum"] > th["bright_fail"]
        or metrics["over_ratio"] > th["over_ratio_fail"]
    ):
        status, _ = _worse(status, "fail"), reasons.append("过曝")
    elif (
        metrics["highlight_ratio"] > th["highlight_warn"]
        or metrics["highlight_flat_ratio"] > th["highlight_flat_warn"]
    ):
        status, _ = _worse(status, "warn"), reasons.append("高光溢出")
    if metrics["contrast"] < th["contrast_fail"]:
        status, _ = _worse(status, "fail"), reasons.append("无细节")
    elif metrics["contrast"] < th["contrast_warn"]:
        status, _ = _worse(status, "warn"), reasons.append("低对比")
    return status, reasons


def analyze_photo(img: np.ndarray, camera: str, th: dict | None = None) -> PhotoQuality:
    """把照片切成 24 块逐块判定，返回区域级质量。

    整体状态口径（**按最差状态占比**，不是平均分）：

        fail 块数 / 24 >= 1/3          → "fail"（该照片大面积不可用）
        否则只要存在 fail 或 warn 块    → "warn"（局部不可用，只gate相关区域的规则）
        否则                          → "ok"

    即：三分之一以上的区域不可用时整张照片判不可用；否则保留可判区域，
    由 `status_for_bbox`（目标级）决定具体某条规则是否被 gate。

    `camera` 为机位名（contract.Camera 之一）；机位 → 默认区域集合的裁剪由
    detect.regions_for_camera 负责，本函数只保证 24 块的状态与位置稳定输出。
    """
    bgr = _as_bgr(img)
    height, width = bgr.shape[:2]
    thresholds = merge_thresholds(th)
    rows = _edges(height, TILE_ROWS)
    cols = _edges(width, TILE_COLS)

    tiles: list[Tile] = []
    for row in range(TILE_ROWS):
        y0, y1 = rows[row], min(rows[row + 1], height)
        if y1 <= y0:                                  # 极小图兜底：至少取 1px 高
            y0, y1 = min(y0, height - 1), min(y0 + 1, height)
        for col in range(TILE_COLS):
            x0, x1 = cols[col], min(cols[col + 1], width)
            if x1 <= x0:                              # 极小图兜底：至少取 1px 宽
                x0, x1 = min(x0, width - 1), min(x0 + 1, width)
            metrics = _tile_metrics(bgr[y0:y1, x0:x1])
            status, reasons = _verdict(metrics, thresholds)
            tiles.append(
                Tile(
                    region=tile_region(row, col),
                    key=tile_key(row, col),
                    bbox=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
                    status=status,
                    reasons=reasons,
                    **metrics,
                )
            )

    counts = {name: sum(1 for t in tiles if t.status == name) for name in ("ok", "warn", "fail")}
    if counts["fail"] * 3 >= TILE_COUNT:
        photo_status = "fail"
    elif counts["fail"] or counts["warn"]:
        photo_status = "warn"
    else:
        photo_status = "ok"

    return PhotoQuality(
        status=photo_status,
        ok=counts["ok"],
        warn=counts["warn"],
        fail=counts["fail"],
        tiles=tiles,
    )


def _overlap(x: int, y: int, w: int, h: int, bbox: list[int]) -> int:
    """两个 [x,y,w,h] 矩形的交叠面积。"""
    bx, by, bw, bh = (int(v) for v in bbox[:4])
    ox = min(x + w, bx + bw) - max(x, bx)
    oy = min(y + h, by + bh) - max(y, by)
    return ox * oy if ox > 0 and oy > 0 else 0


def status_for_bbox(quality: PhotoQuality, bbox: list[int]) -> str:
    """目标级质量：取与 `bbox` 相交的所有 tile 中最差的状态。

    - 无相交 tile → "fail"：目标落在画面外、或小到没有落在任何一块上，
      此时不得用"全图最好的一块"去代表它（F01 §2 对 V3 的修正）。
    - 退化 bbox（宽或高为 0）按中心点是否落在块内判断。
    """
    tiles = list(getattr(quality, "tiles", None) or [])
    if not tiles or not bbox or len(bbox) < 4:
        return "fail"

    x, y, w, h = (int(v) for v in bbox[:4])
    if w < 0 or h < 0:
        return "fail"

    worst: str | None = None
    for tile in tiles:
        if _overlap(x, y, w, h, tile.bbox) > 0:
            worst = tile.status if worst is None else _worse(worst, tile.status)

    if worst is None:
        cx, cy = x + w // 2, y + h // 2
        for tile in tiles:
            tx, ty, tw, th = (int(v) for v in tile.bbox[:4])
            if tx <= cx <= tx + tw and ty <= cy <= ty + th:
                worst = tile.status if worst is None else _worse(worst, tile.status)

    return worst or "fail"


def dhash(img: np.ndarray, size: int = 8) -> int:
    """感知哈希（dHash），返回 64 位整数：同图重压缩/缩放后距离很小。"""
    bgr = _as_bgr(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    """两个哈希的汉明距离。"""
    return int(bin(int(a) ^ int(b)).count("1"))


def to_bgr_array(img: np.ndarray) -> np.ndarray:
    """对外暴露的图像归一化（报告模块也要画图，避免各自实现一套）。"""
    return _as_bgr(img)


def load_cjk_font(font_path: str | None = None, size: int = 18):
    """加载中文字体；返回 (font, is_cjk)。找不到中文字体时返回默认位图字体（纯 ASCII）。"""
    from PIL import ImageFont

    candidates = [font_path] if font_path else []
    if not font_path:
        try:
            from .config import find_cjk_font

            candidates = [find_cjk_font()]
        except Exception:  # pragma: no cover - 无 config 时也要能跑
            candidates = []

    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.exists():
            continue
        try:
            return ImageFont.truetype(str(path), size), True
        except Exception:
            continue
    return ImageFont.load_default(), False


def save_pil_image(pil_image, out_path: str | Path) -> str:
    """用 PIL 落盘：cv2.imwrite 在 Windows 上写不了中文路径。"""
    path = Path(out_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".bmp": "BMP"}.get(
        path.suffix.lower(), "PNG"
    )
    if fmt == "JPEG":
        pil_image.convert("RGB").save(path, fmt, quality=92)
    else:
        pil_image.save(path, fmt)
    return str(path)


def annotate_quality(
    img: np.ndarray, quality: PhotoQuality, out_path: str | Path, font_path: str | None = None
) -> str:
    """把 24 块的状态画到照片上（PIL + 中文字体），返回写出路径。

    块边框：绿=正常 / 黄=警告 / 红=不达标；块内标注「状态 原因」，
    底部加一条图例与整图计数。找不到中文字体时自动降级为英文标签（OK/WARN/BAD），
    不会出现 `?` 乱码。
    """
    from PIL import Image, ImageDraw

    bgr = _as_bgr(img)
    height, width = bgr.shape[:2]
    pil_image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    base_size = max(12, min(34, int(min(width, height) / 55)))
    font, has_cjk = load_cjk_font(font_path, base_size)
    small_font, _ = load_cjk_font(font_path, max(9, int(base_size * 0.62)))
    legend_font, _ = load_cjk_font(font_path, max(12, int(base_size * 0.9)))

    stroke = max(2, min(6, int(min(width, height) / 320)))
    pad = max(4, stroke + 3)

    for tile in quality.tiles:
        x, y, w, h = (int(v) for v in tile.bbox[:4])
        color = STATUS_COLOR_RGB.get(tile.status, (95, 99, 104))
        draw.rectangle([x + stroke // 2, y + stroke // 2, x + w - 1 - stroke // 2, y + h - 1 - stroke // 2],
                       outline=color, width=stroke)

        if has_cjk:
            head = STATUS_LABEL_CN.get(tile.status, tile.status)
            detail = "/".join(tile.reasons)
        else:
            head = STATUS_LABEL_EN.get(tile.status, tile.status)
            detail = "/".join(REASON_EN.get(r, r) for r in tile.reasons)

        limit = max(8, w - 2 * pad)
        text = f"{head} {detail}".strip()
        tile_font = font
        if draw.textlength(text, font=tile_font) > limit:
            text = head                      # 块太窄：先只留状态词
        if draw.textlength(text, font=tile_font) > limit:
            tile_font = small_font           # 还是放不下：换小字号

        box = draw.textbbox((0, 0), text, font=tile_font)
        tw, th = box[2] - box[0], box[3] - box[1]
        lab_x, lab_y = x + pad, y + pad
        draw.rectangle([lab_x - 3, lab_y - 3, lab_x + tw + 3, lab_y + th + 5], fill=(0, 0, 0))
        draw.text((lab_x, lab_y - box[1] + 1), text, font=tile_font, fill=color)

    bar_h = max(28, int(base_size * 1.9))
    strip = Image.new("RGB", (width, bar_h), (33, 33, 33))
    strip_draw = ImageDraw.Draw(strip)
    legend_y = max(4, (bar_h - base_size) // 2)
    legend = (
        f"整图：{STATUS_LABEL_CN.get(quality.status, quality.status)}"
        f"（正常 {quality.ok} · 警告 {quality.warn} · 不达标 {quality.fail}）　"
        "绿=正常 黄=警告 红=不达标　块内文字为原因"
        if has_cjk
        else (
            f"overall: {STATUS_LABEL_EN.get(quality.status, quality.status)}"
            f" (ok {quality.ok} / warn {quality.warn} / fail {quality.fail})  "
            "green=ok yellow=warn red=bad"
        )
    )
    strip_draw.text((pad, legend_y), legend, font=legend_font, fill=(236, 236, 236))
    for index, name in enumerate(("ok", "warn", "fail")):
        chip_x = width - pad - (3 - index) * int(base_size * 2.4)
        strip_draw.rectangle(
            [chip_x, legend_y + 2, chip_x + int(base_size * 0.9), legend_y + base_size - 2],
            fill=STATUS_COLOR_RGB[name],
        )

    canvas = Image.new("RGB", (width, height + bar_h), (255, 255, 255))
    canvas.paste(pil_image, (0, 0))
    canvas.paste(strip, (0, height))
    return save_pil_image(canvas, out_path)
