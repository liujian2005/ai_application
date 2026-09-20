"""VLM 语义判定层（契约见 docs/prd/00-foundation/模块接口与实现约定.md §6）。

双模式由 ADR-0005 决定，本模块只负责"怎么问、怎么解析、怎么标注"：

- ``mock``：离线占位，**不发起任何网络请求**。结论由确定性图像统计 + 规则类别策略产生，
  ``issue`` 恒带 ``[演示模式]`` 前缀，``raw`` 恒带 ``{"mock": true, "basis": ...}``。
  占位结论不得被当作真实模型结论留档（CONTEXT.md 红线 3）。
- ``openai_compat``：POST ``{base_url}/chat/completions`` 的真实调用。图片先按 ``bbox`` 裁剪、
  必要时放大到短边 512px 再送审（分区域裁剪是已知最有效的精度提升手段，ADR-0002）；
  要求模型只输出 JSON，``hit=null`` 表示证据不足；模型给出的坐标以送审图为基准，
  返回前统一换算回原图坐标。
  规则声明 ``observation: count`` 时改问"数出件数"：模型只返回 ``count``（数不清必须给 null
  并在 ``issue`` 说明原因），**是否违规由引擎按 ``threshold`` 计算**，模型不参与合规判断
  （见 docs/output/真实链路验证.md §4.3）。

工程约束：
- 任何异常（超时/网络/解析/坏图）都不得向上抛出，一律转成 ``hit=None`` 的结论，避免中断整批检查；
- API Key 不得出现在日志、异常消息或返回值中（统一经 :func:`_redact` 脱敏）；
- import 期无副作用：不读 ``.env``、不建连接。
"""
from __future__ import annotations

import base64
import io
import json
import logging
import re
import statistics
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - 图片缩放/连通域统计优先用 OpenCV，缺失时降级
    cv2 = None

try:
    import requests
except Exception:  # pragma: no cover - mock 模式不依赖 requests
    requests = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

logger = logging.getLogger(__name__)

PROVIDER_MOCK = "mock"
PROVIDER_OPENAI_COMPAT = "openai_compat"
MOCK_PREFIX = "[演示模式]"

MIN_SIDE = 512                  # 裁剪后短边不足此值则放大
MAX_SIDE = 2048                 # 长边上限，避免超大图的 token 成本
JPEG_QUALITY = 92
MAX_TOKENS = 512
RETRY_TIMES = 1                 # 首次之外的额外重试次数

MOCK_BLOB_STRONG = 0.18         # 显著连通域占比 ≥ 强阈值 → 疑似杂物
MOCK_BLOB_WEAK = 0.06           # ≤ 弱阈值 → 未发现杂物
MOCK_BLOB_MAX = 0.60            # 占比超过此值说明"整个区域都偏暗/偏亮"，不认作局部杂物
DARK_ABS = 85                   # 明确偏暗像素上限（绝对亮度锚点，避免相对阈值在暗场景整体翻转）
BRIGHT_ABS = 215                # 明确偏亮像素下限
BLOB_MIN_SOLIDITY = 0.45        # 连通域紧致度下限（排除细长阴影/纹理）
BLOB_MIN_AREA_RATIO = 0.004     # 连通域最小面积占比
BLOB_RULES = ("CS-001", "CS-002")   # 做统计判定的"杂物类"规则
FLOOR_Y = 0.5                   # 连通域中心位于此比例以下才认作地面/通道
EVIDENCE_MIN_LUM = 40.0
EVIDENCE_MAX_LUM = 240.0
EVIDENCE_MIN_CONTRAST = 12.0
CONF_INCONSISTENT = 0.45        # 自一致性不一致时的置信度上限（<0.5 → 引擎判为疑似，ADR-0004 T3）
CONF_HIT_MAX = 0.86
CONF_PASS_MAX = 0.88
CONF_PASS_BASE = 0.72           # 无杂物结论的置信度需高于引擎阈值(0.70)，否则合规项会被误判为疑似
CONF_HIT_BASE = 0.72

ABSTAIN_REASONS = {
    "照片有效性": "照片有效性由离线质量门控（quality_gate）判定，占位语义模型不作结论",
    "挂装": "衣架朝向/材质颜色一致属细粒度辨识，离线占位模型不具备该能力",
    "叠装": "件数计数与堆放平稳属视觉模型的已知短板（ADR-0002），占位模型拒绝给结论",
    "模特": "上下装完整性/成双/吊牌外露属语义理解，离线占位模型不具备该能力",
    "鞋包配件": "成双与朝向需实例匹配，离线占位模型不具备该能力",
    "价签": "价签存在性/朝向/文字可读性属小目标识别，离线占位模型不具备该能力",
    "清洁与安全": "该项需语义理解（通道占用/商品落地/污渍性质），离线占位模型拒绝给结论",
}
ABSTAIN_DEFAULT = "离线占位模型对该项不具备判定能力"


# ────────────────────────────── 数据契约 ──────────────────────────────

@dataclass
class VLMResult:
    hit: bool | None                    # None = 无法判断（证据不足）
    confidence: float                   # 0-1
    issue: str | None = None
    bbox: list[int] | None = None       # 原图像素坐标 [x, y, w, h]
    count: int | None = None            # observation=count 的规则：模型报出的件数（hit 由引擎判）
    raw: dict = field(default_factory=dict)

    @property
    def is_mock(self) -> bool:
        """占位结论标记：供引擎/报告强制标注"演示模式"（ADR-0005）。"""
        return bool(self.raw.get("mock"))


class VLMClient(Protocol):
    provider: str
    model: str | None

    def judge(self, img, rule, bbox: list[int] | None = None,
              context: dict | None = None) -> VLMResult:
        ...


# ────────────────────────────── 通用小工具 ──────────────────────────────

def _redact(text: Any, secret: str | None = None) -> str:
    """脱敏：Key 永远不得出现在日志、异常消息或返回值里。"""
    out = str(text)
    if secret:
        out = out.replace(secret, "***")
    out = re.sub(r"(?i)(authorization[\"']?\s*[:=]\s*)(bearer\s+)?\S+", r"\1***", out)
    out = re.sub(r"\bsk-[A-Za-z0-9_\-]{6,}", "***", out)
    return out


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _stable_hash(text: str) -> int:
    """跨进程/跨运行稳定的散列（不用内置 hash，避免 PYTHONHASHSEED 影响可复现性）。"""
    return zlib.crc32(str(text).encode("utf-8")) & 0xFFFFFFFF


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """读取 Rule 字段：兼容 dataclass 实例与 rules.yaml 的 dict。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _cfg_field(obj: Any, name: str, default: Any = "") -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _fmt(value: Any, nd: int = 3) -> str:
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def _brief(obj: Any, limit: int = 320) -> str:
    try:
        text = json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(obj)
    return text if len(text) <= limit else text[:limit] + "…"


# ────────────────────────────── 图像处理 ──────────────────────────────

def _as_uint8(arr: np.ndarray) -> np.ndarray | None:
    if arr.size == 0:
        return None
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == bool:
        return arr.astype(np.uint8) * 255
    data = np.asarray(arr)
    if np.issubdtype(data.dtype, np.floating):
        try:
            if float(np.nanmax(data)) <= 1.0:
                data = data * 255.0
        except ValueError:
            return None
    data = np.nan_to_num(data, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(data, 0, 255).astype(np.uint8)


def _to_bgr(img: Any) -> np.ndarray | None:
    """把 np.ndarray / PIL.Image / bytes / 路径统一成 BGR uint8 数组；无法识别返回 None。"""
    if img is None:
        return None
    if isinstance(img, np.ndarray):
        arr = img
    elif isinstance(img, (bytes, bytearray)):
        data = bytes(img)
        arr = None
        if cv2 is not None:
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is None and Image is not None:
            try:
                arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[:, :, ::-1]
            except Exception:
                return None
        if arr is None:
            return None
    elif isinstance(img, (str, Path)):
        arr = None
        if cv2 is not None:
            arr = cv2.imread(str(img), cv2.IMREAD_COLOR)
        if arr is None and Image is not None:
            try:
                arr = np.asarray(Image.open(str(img)).convert("RGB"))[:, :, ::-1]
            except Exception:
                return None
        if arr is None:
            return None
    elif Image is not None and isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"))[:, :, ::-1]
    else:
        try:
            arr = np.asarray(img)
        except Exception:
            return None
        if arr.dtype == object:
            return None

    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 2:
        arr = np.repeat(arr[:, :, :1], 3, axis=2)
    else:
        return None

    arr = _as_uint8(arr)
    if arr is None or arr.shape[0] < 1 or arr.shape[1] < 1:
        return None
    return np.ascontiguousarray(arr)


def _crop(img: np.ndarray, bbox: list[int] | None) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """按 bbox（原图坐标 [x,y,w,h]）裁剪；bbox 无效时退化为整图。返回 (裁剪图, 裁剪框)。"""
    h, w = int(img.shape[0]), int(img.shape[1])
    whole = (0, 0, w, h)
    if not bbox or len(bbox) < 4:
        return img, whole
    try:
        x, y, bw, bh = (_as_int(v) for v in bbox[:4])
    except (TypeError, ValueError):
        return img, whole
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    bw = max(1, min(bw, w - x))
    bh = max(1, min(bh, h - y))
    if bw <= 1 or bh <= 1:
        return img, whole
    return img[y:y + bh, x:x + bw], (x, y, bw, bh)


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if cv2 is not None:
        interp = cv2.INTER_AREA if (width * height) < (img.shape[0] * img.shape[1]) else cv2.INTER_CUBIC
        return cv2.resize(img, (width, height), interpolation=interp)
    if Image is not None:
        pil = Image.fromarray(img[:, :, ::-1])
        return np.asarray(pil.resize((width, height), Image.BICUBIC))[:, :, ::-1]
    raise RuntimeError("缺少 OpenCV 与 Pillow，无法缩放图片")


def _resize_for_model(crop: np.ndarray, min_side: int = MIN_SIDE,
                      max_side: int = MAX_SIDE) -> tuple[np.ndarray, float]:
    """裁剪后短边不足 min_side 则放大；长边超过 max_side 则收缩。返回 (送审图, 缩放系数)。"""
    h, w = int(crop.shape[0]), int(crop.shape[1])
    short, long_side = min(h, w), max(h, w)
    scale = 1.0
    if short < min_side:
        scale = min_side / float(short)
    if long_side * scale > max_side:
        scale = max_side / float(long_side)
    if abs(scale - 1.0) < 1e-3:
        return crop, 1.0
    width = max(1, int(round(w * scale)))
    height = max(1, int(round(h * scale)))
    if (width, height) == (w, h):
        return crop, 1.0
    return _resize(crop, width, height), width / float(w)


def _encode_data_url(img: np.ndarray) -> str:
    """BGR 图 → data:image/jpeg;base64,...（PNG 兜底，保证不因编解码失败中断）。"""
    if cv2 is not None:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    if Image is None:
        raise RuntimeError("缺少 OpenCV 与 Pillow，无法编码图片")
    stream = io.BytesIO()
    Image.fromarray(img[:, :, ::-1]).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    if cv2 is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return np.clip(0.114 * b + 0.587 * g + 0.299 * r, 0, 255).astype(np.uint8)


def _edge_density(gray: np.ndarray) -> float:
    if cv2 is not None:
        edges = cv2.Canny(gray, 60, 160)
        return float(np.count_nonzero(edges)) / float(edges.size)
    data = gray.astype(np.float32)
    magnitude = np.zeros_like(data)
    magnitude[:, 1:] += np.abs(np.diff(data, axis=1))
    magnitude[1:, :] += np.abs(np.diff(data, axis=0))
    return float(np.count_nonzero(magnitude > 40)) / float(data.size)


def _largest_compact_component(mask: np.ndarray, min_area: float) -> tuple | None:
    """mask 里最大的"紧致"连通块：面积 ≥ min_area 且填充率 ≥ BLOB_MIN_SOLIDITY。

    返回 (面积, 填充率, [x, y, w, h], 中心 y)；没有合格连通块返回 None。
    """
    if int(mask.sum()) == 0:
        return None
    if cv2 is not None:
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best: tuple[float, float, list[int], float] | None = None
        for i in range(1, count):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            bw = float(stats[i, cv2.CC_STAT_WIDTH])
            bh = float(stats[i, cv2.CC_STAT_HEIGHT])
            solidity = area / max(bw * bh, 1.0)
            if solidity < BLOB_MIN_SOLIDITY:
                continue
            if best is None or area > best[0]:
                box = [int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                       int(bw), int(bh)]
                best = (area, solidity, box, float(centroids[i][1]))
        return best

    ys, xs = np.nonzero(mask)
    area = float(mask.sum())
    box = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    solidity = area / max(float(box[2] * box[3]), 1.0)
    if area < min_area or solidity < BLOB_MIN_SOLIDITY:
        return None
    return (area, solidity, box, box[1] + box[3] / 2.0)


def _blob_metrics(gray: np.ndarray) -> dict:
    """最大"显著连通域"：明确偏暗(<85)或明确偏亮(>215)像素构成的最大紧致连通块。

    杂物/纸箱/污渍在正常的门店曝光下通常表现为这样一块局部区域，是占位判定使用的
    形状统计量（见 MockVLM 的 basis）。亮度锚点取绝对值而非相对中位数：区域被暗色
    物体占据大半时，相对阈值会整体翻转，把背景当作物体。
    """
    height, width = int(gray.shape[0]), int(gray.shape[1])
    total = float(height * width)
    metrics = {
        "blob_ratio": 0.0,
        "blob_solidity": 0.0,
        "blob_center_y": 0.0,
        "blob_box": None,
        "blob_backend": "none",
        "blob_polarity": None,
    }
    if total <= 0:
        return metrics
    metrics["median_lum"] = round(float(np.median(gray)), 2)
    min_area = max(BLOB_MIN_AREA_RATIO * total, 64.0)
    best: tuple | None = None
    metrics["blob_backend"] = "cv2" if cv2 is not None else "numpy"
    for polarity, mask in (("dark", gray < DARK_ABS), ("bright", gray > BRIGHT_ABS)):
        found = _largest_compact_component(mask.astype(np.uint8), min_area)
        if found is None:
            continue
        if best is None or found[0] > best[0][0]:
            best = (found, polarity)
    if best is None:
        return metrics
    (area, solidity, box, center_y), polarity = best
    metrics.update({
        "blob_ratio": round(area / total, 4),
        "blob_solidity": round(solidity, 4),
        "blob_center_y": round(center_y / float(height), 4),
        "blob_box": box,
        "blob_polarity": polarity,
    })
    return metrics


def _image_stats(bgr: np.ndarray) -> dict:
    gray = _gray(bgr)
    data = gray.astype(np.float32)
    stats = {
        "size": [int(bgr.shape[1]), int(bgr.shape[0])],
        "mean_lum": round(float(data.mean()), 2),
        "contrast": round(float(data.std()), 2),
        "dark_ratio": round(float((gray < 60).mean()), 4),
        "edge_density": round(_edge_density(gray), 4),
    }
    stats.update(_blob_metrics(gray))
    return stats


def _stats_text(stats: Mapping[str, Any]) -> str:
    polarity = {"dark": "偏暗", "bright": "偏亮"}.get(stats.get("blob_polarity"), "偏暗/偏亮")
    return (
        f"区域 {stats.get('size', [0, 0])[0]}×{stats.get('size', [0, 0])[1]}，"
        f"平均亮度 {_fmt(stats.get('mean_lum'), 1)}，对比度 {_fmt(stats.get('contrast'), 1)}，"
        f"边缘密度 {_fmt(stats.get('edge_density'), 3)}，"
        f"最大{polarity}连通域占比 {_fmt(stats.get('blob_ratio'), 3)}（{stats.get('blob_backend')}）"
    )


def _clamp_box(box: list[int], width: int, height: int) -> list[int]:
    x = max(0, min(int(box[0]), width - 1))
    y = max(0, min(int(box[1]), height - 1))
    w = max(1, min(int(box[2]), width - x))
    h = max(1, min(int(box[3]), height - y))
    return [x, y, w, h]


def _map_bbox_to_original(bbox: list[int], sent_shape: tuple, crop_box: tuple[int, int, int, int],
                          orig_shape: tuple) -> list[int] | None:
    """送审图坐标 → 原图坐标。裁剪+缩放后必须做这一步，否则 bbox 会整体偏移/缩放错。"""
    if not bbox or len(bbox) < 4:
        return None
    sent_h, sent_w = int(sent_shape[0]), int(sent_shape[1])
    orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
    x0, y0, crop_w, crop_h = (int(v) for v in crop_box)
    x, y, w, h = (_as_int(v) for v in bbox[:4])
    if w <= 0 or h <= 0:
        return None
    if (x + w > sent_w * 1.05 or y + h > sent_h * 1.05) and w > x and h > y:
        # 模型误用 [x1, y1, x2, y2]
        w, h = w - x, h - y
        if w <= 0 or h <= 0:
            return None
    sx = crop_w / float(sent_w)
    sy = crop_h / float(sent_h)
    left = x0 + int(round(x * sx))
    top = y0 + int(round(y * sy))
    right = x0 + int(round((x + w) * sx))
    bottom = y0 + int(round((y + h) * sy))
    left = max(x0, min(left, x0 + crop_w, orig_w - 1))
    top = max(y0, min(top, y0 + crop_h, orig_h - 1))
    right = max(left + 1, min(right, x0 + crop_w, orig_w))
    bottom = max(top + 1, min(bottom, y0 + crop_h, orig_h))
    return [left, top, right - left, bottom - top]


# ────────────────────────────── Mock（离线占位） ──────────────────────────────

class MockVLM:
    """离线占位判定：结论只来自确定性图像统计 + 规则类别策略，不发起任何网络请求。

    判定依据（逐条写进 ``raw["basis"]`` 以便复核）：

    1. 统计量：区域平均亮度、对比度（标准差）、边缘密度、**最大显著连通域占比**
       （明确偏暗 < 85 或明确偏亮 > 215 的像素构成的最大紧致连通块——填充率 ≥ 0.45——
       占区域面积的比例，由 OpenCV 连通域或 numpy 兜底计算）；
    2. 仅对"杂物类"规则（``CS-001``/``CS-002``）做带状判定：
       占比 ∈ [强阈值 0.18, 0.60] 且连通块中心位于画面下半 → ``hit=True``（疑似杂物，bbox = 该连通块）；
       占比 ≤ 弱阈值(0.06) → ``hit=False``；落在两者之间、占比 > 0.60（整个区域都偏暗/偏亮）
       或连通块位于上半部 → ``hit=None``（证据不足，拒绝猜测）；
    3. 阈值带按 ``rule.id`` 的 crc32 稳定散列做 ±4% 微扰：结果只依赖 (图像, rule.id)，
       同一张图同一规则任意次调用完全一致，且与 ``PYTHONHASHSEED`` 无关；
    4. 其余规则（计数/材质/小目标/语义理解）一律 ``hit=None``：占位模型不具备该能力，
       不编造结论；``method: human`` 的规则同样恒为 ``None``；
    5. 区域亮度过暗/过曝、对比度过低，或 ``context["region_status"] == "fail"`` → ``hit=None``。
    """

    provider = PROVIDER_MOCK
    model: str | None = None

    def __init__(self, thresholds: Mapping[str, float] | None = None) -> None:
        self.thresholds = dict(thresholds or {})

    def judge(self, img, rule, bbox: list[int] | None = None,
              context: dict | None = None) -> VLMResult:
        rule_id = str(_field(rule, "id", "") or "")
        category = str(_field(rule, "category", "") or "")
        base = {"mock": True, "provider": PROVIDER_MOCK, "rule_id": rule_id, "category": category,
                "note": "离线占位判定：结论仅由确定性图像统计产生，不代表真实视觉模型能力"}
        try:
            image = _to_bgr(img)
            if image is None:
                return self._abstain(base, "图像无法读取（空图或格式不支持）", rule_id=rule_id)
            crop, crop_box = _crop(image, bbox)
            stats = _image_stats(crop)
            base["metrics"] = stats
            base["crop_box"] = list(crop_box)
            common = _stats_text(stats)

            method = str(_field(rule, "method", "") or "")
            region_status = str((context or {}).get("region_status", "") or "")

            if method == "human":
                return self._abstain(base, f"{ABSTAIN_DEFAULT}；规则声明为人工/现场判定（T2）", common)
            if region_status == "fail":
                return self._abstain(base, "区域照片质量门控为 fail，证据不足", common, confidence=0.2)

            policy = self._policy(rule)
            if policy == "blob":
                return self._blob_judge(image, crop, crop_box, stats, rule, rule_id, base, common)
            if policy == "abstain":
                reason = ABSTAIN_REASONS.get(category, ABSTAIN_DEFAULT)
                return self._abstain(base, reason, common)
            return self._abstain(base, f"未支持的占位策略 {policy}，证据不足", common)
        except Exception as exc:   # 占位判定同样不得中断整批检查
            err = _redact(f"{type(exc).__name__}: {exc}")
            logger.warning("MockVLM 判定异常（已跳过本项）：%s", err)
            return VLMResult(hit=None, confidence=0.0,
                             issue=f"{MOCK_PREFIX} 占位判定异常，证据不足", bbox=None,
                             raw={**base, "basis": f"占位判定异常：{err}", "error": err})

    def _policy(self, rule) -> str:
        threshold = _field(rule, "threshold", {}) or {}
        declared = str(threshold.get("mock_policy", "")) if isinstance(threshold, Mapping) else ""
        if declared:
            return declared
        return "blob" if str(_field(rule, "id", "")) in BLOB_RULES else "abstain"

    def _blob_judge(self, image: np.ndarray, crop: np.ndarray, crop_box: tuple[int, int, int, int],
                    stats: dict, rule, rule_id: str, base: dict, common: str) -> VLMResult:
        threshold = _field(rule, "threshold", {}) or {}
        strong = float(self.thresholds.get("mock_blob_strong",
                                           threshold.get("mock_blob_strong", MOCK_BLOB_STRONG)))
        weak = float(self.thresholds.get("mock_blob_weak",
                                         threshold.get("mock_blob_weak", MOCK_BLOB_WEAK)))
        cap = float(self.thresholds.get("mock_blob_cap",
                                        threshold.get("mock_blob_cap", MOCK_BLOB_MAX)))
        jitter = ((_stable_hash(rule_id) % 9) - 4) / 100.0     # ±4%，按 rule.id 稳定
        strong *= 1.0 + jitter
        weak *= 1.0 + jitter
        seed = _stable_hash(rule_id)
        band = (f"占比阈值带 {_fmt(weak)}~{_fmt(strong)}、上限 {_fmt(cap)}"
                f"（rule.id 稳定散列 crc32={seed:08x} 微扰）")

        if stats["mean_lum"] < EVIDENCE_MIN_LUM:
            return self._abstain(base, f"区域过暗（平均亮度 {_fmt(stats['mean_lum'], 1)}），证据不足",
                                 common, confidence=0.2)
        if stats["mean_lum"] > EVIDENCE_MAX_LUM:
            return self._abstain(base, f"区域过曝（平均亮度 {_fmt(stats['mean_lum'], 1)}），证据不足",
                                 common, confidence=0.2)
        if stats["contrast"] < EVIDENCE_MIN_CONTRAST:
            return self._abstain(base, f"区域缺乏细节（对比度 {_fmt(stats['contrast'], 1)}），证据不足",
                                 common, confidence=0.2)

        ratio = float(stats["blob_ratio"])
        box = stats.get("blob_box")
        floor_ok = float(stats.get("blob_center_y", 0.0)) >= FLOOR_Y
        hit: bool | None
        if ratio <= weak:
            hit, confidence = False, min(CONF_PASS_MAX, CONF_PASS_BASE + (weak - ratio) * 0.8)
            issue = None
            verdict = f"占比 {_fmt(ratio)} ≤ 弱阈值 → 未发现杂物"
        elif ratio >= strong and ratio <= cap and floor_ok:
            hit, confidence = True, min(CONF_HIT_MAX, CONF_HIT_BASE + (ratio - strong) * 0.9)
            issue = MOCK_PREFIX + " " + self._blob_issue(rule_id)
            verdict = f"占比 {_fmt(ratio)} ∈ [{_fmt(strong)}, {_fmt(cap)}] 且连通块位于画面下半 → 疑似杂物"
        else:
            hit, confidence = None, 0.3
            if ratio > cap:
                why = f"显著区域占区域 {_fmt(ratio)}（超过 {_fmt(cap)}），无法认定为局部杂物"
            elif ratio >= strong and not floor_ok:
                why = "连通块位于画面上半部，无法判为地面/通道杂物"
            else:
                why = "统计量落在阈值带内，证据不足"
            issue = f"{MOCK_PREFIX} 无法判断：{why}"
            verdict = why

        out_bbox = None
        if hit:
            origin = box if box else [0, 0, int(crop.shape[1]), int(crop.shape[0])]
            out_bbox = _clamp_box([crop_box[0] + origin[0], crop_box[1] + origin[1], origin[2], origin[3]],
                                  int(image.shape[1]), int(image.shape[0]))
        raw = {**base, "basis": f"{common}；{band}；{verdict}", "seed": seed,
               "blob_box_crop": box, "bbox": out_bbox,
               "thresholds": {"strong": round(strong, 4), "weak": round(weak, 4), "cap": cap}}
        return VLMResult(hit=hit, confidence=round(float(confidence), 4), issue=issue,
                         bbox=out_bbox, raw=raw)

    def _blob_issue(self, rule_id: str) -> str:
        if rule_id.startswith("CS-001"):
            return "疑似地面或层板存在垃圾/污渍（占位结论，非真实模型结论）"
        if rule_id.startswith("CS-002"):
            return "疑似存在纸箱、补货袋等杂物（若位于顾客动线则需清理；占位结论）"
        return "疑似存在杂物或异常物体（占位结论）"

    def _abstain(self, base: dict, reason: str, common: str | None = None,
                 rule_id: str = "", confidence: float = 0.0) -> VLMResult:
        basis = f"未作判定：{reason}" + (f"；{common}" if common else "")
        tail = "" if "证据不足" in reason else "，证据不足"
        return VLMResult(hit=None, confidence=round(float(confidence), 4),
                         issue=f"{MOCK_PREFIX} {reason}{tail}", bbox=None,
                         raw={**base, "basis": basis, "rule_id": rule_id or base.get("rule_id", "")})


# ────────────────────────────── 真实调用（OpenAI 兼容） ──────────────────────────────

SYSTEM_PROMPT = (
    "你是服装门店陈列稽核的视觉判定助手。只输出一个 JSON 对象，不输出解释文字、不输出 markdown 代码块。"
    "证据不足时必须返回 \"hit\": null，并在 \"issue\" 里说明原因，绝对禁止猜测。"
)

OUTPUT_SCHEMA = ('{"hit": true | false | null, "confidence": 0.0~1.0, '
                 '"issue": "中文说明" | null, "bbox": [x, y, w, h] | null}')

COUNT_SYSTEM_PROMPT = (
    "你是服装门店陈列稽核的视觉计数助手。只输出一个 JSON 对象，不输出解释文字、不输出 markdown 代码块。"
    "只报你真正数清的件数；数不清时必须返回 \"count\": null，并在 \"issue\" 里说明原因，"
    "绝对禁止猜测、估计或给出区间。你不需要判断是否违规，是否合规由系统按规则阈值计算。"
)

COUNT_OUTPUT_SCHEMA = ('{"count": <整数件数> | null, "confidence": 0.0~1.0, '
                       '"issue": "中文说明" | null}')

FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)


def _observation_mode(rule) -> str:
    """判定模式：``count`` = 模型只报观察量（hit 由引擎按 threshold 算）；``hit`` = 模型自己判命中。

    ``observation: count`` 消除"模型既报件数又报合规结论"带来的自相矛盾空间
    （见 docs/output/真实链路验证.md §4.3）。
    """
    return "count" if str(_field(rule, "observation", "") or "").strip() == "count" else "hit"


def _maybe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _extract_json_object(text: str) -> dict | None:
    """从模型输出里提取第一个 JSON 对象（容错：代码块、前后解释文字）。"""
    if not text:
        return None
    candidates: list[str] = [text.strip()]
    candidates += [m.group(1) for m in FENCE_RE.finditer(text)]
    candidates += _balanced_objects(text)
    for candidate in candidates:
        if not candidate:
            continue
        obj = _maybe_json(candidate)
        if isinstance(obj, dict):
            return obj
    return None


def _balanced_objects(text: str, limit: int = 5) -> list[str]:
    """按花括号配对扫出候选 JSON 片段（跳过字符串字面量与转义）。"""
    found: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                found.append(text[start:index + 1])
                if len(found) >= limit:
                    break
                start = None
    return found


def _extract_model_payload(body_text: str) -> dict | None:
    """从 HTTP 响应体里取出模型的 JSON 判定对象（兼容 OpenAI 响应包壳与裸文本）。"""
    envelope = _maybe_json(body_text)
    if isinstance(envelope, dict):
        choices = envelope.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0] if isinstance(choices[0], Mapping) else {}
            message = first.get("message") if isinstance(first.get("message"), Mapping) else {}
            content = message.get("content", first.get("text"))
            if isinstance(content, Mapping):
                return dict(content)
            if isinstance(content, list):
                content = "".join(str(part.get("text", "")) for part in content
                                  if isinstance(part, Mapping))
            if isinstance(content, str):
                return _extract_json_object(content)
            return None
        if "hit" in envelope:
            return envelope
        return None
    return _extract_json_object(body_text)


def _coerce_hit(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) if value in (0, 1) else None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes", "y", "1", "是", "命中", "有"}:
            return True
        if text in {"false", "no", "n", "0", "否", "未命中", "无"}:
            return False
        return None
    return None


def _coerce_confidence(value: Any, default: float = 0.5) -> float:
    if isinstance(value, bool):
        return default
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return default
    if 1.0 < conf <= 100.0:      # 有的模型给百分制
        conf /= 100.0
    return round(_clamp(conf, 0.0, 1.0), 4)


def _coerce_issue(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "nan"}:
        return None
    return text[:300]


def _coerce_count(value: Any) -> int | None:
    """件数解析：只接受非负整数；null/无法判断/空/非标量 → None（宁可说不知道，也不猜数字）。"""
    if value is None or isinstance(value, bool) or isinstance(value, (Mapping, list, tuple, set)):
        return None
    if isinstance(value, (int, float)):
        try:
            number = int(round(float(value)))
        except (TypeError, ValueError, OverflowError):
            return None
    else:
        text = str(value).strip()
        if not text or text.lower() in {"null", "none", "nan", "无法判断", "数不清"}:
            return None
        match = re.search(r"-?\d+", text)
        if not match:
            return None
        number = int(match.group())
    return number if number >= 0 else None


def _parse_bbox(value: Any) -> list[int] | None:
    if isinstance(value, Mapping):
        keys = ("x", "y", "w", "h")
        if all(k in value for k in keys):
            value = [value[k] for k in keys]
        elif all(k in value for k in ("x1", "y1", "x2", "y2")):
            x1, y1, x2, y2 = (value[k] for k in ("x1", "y1", "x2", "y2"))
            value = [x1, y1, _as_int(x2) - _as_int(x1), _as_int(y2) - _as_int(y1)]
        else:
            return None
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        box = [_as_int(v) for v in value[:4]]
    except (TypeError, ValueError):
        return None
    return box


def _build_prompt(rule, context: Mapping[str, Any] | None, sent_shape: tuple,
                  crop_box: tuple[int, int, int, int], orig_shape: tuple, scale: float,
                  mode: str = "hit") -> str:
    ctx = dict(context or {})
    camera = str(ctx.get("camera") or "").strip()
    if not camera:
        cameras = _field(rule, "cameras", ()) or ()
        camera = cameras if isinstance(cameras, str) else "/".join(str(c) for c in cameras)
    brand = ctx.get("brand_params") or _field(rule, "brand_params", {}) or {}
    threshold = _field(rule, "threshold", {}) or {}
    hint = str(ctx.get("task_hint") or "").strip()
    sent_w, sent_h = int(sent_shape[1]), int(sent_shape[0])
    orig_w, orig_h = int(orig_shape[1]), int(orig_shape[0])

    lines = [
        ("请针对下面这一条陈列检查规则，数出本次送审图片中目标陈列组内的商品件数。"
         if mode == "count" else
         "请针对下面这一条陈列检查规则，判断本次送审图片中是否命中该问题。"),
        "【检查项】",
        f"- 规则编号：{_field(rule, 'id', '')}",
        f"- 规则类别：{_field(rule, 'category', '')}",
        f"- 规则标题：{_field(rule, 'title', '')}",
        f"- 规则条文：{_field(rule, 'statement', '')}",
        f"- 拍摄机位：{camera or '未指定'}",
        f"- 品牌参数：{_brief(brand)}",
        f"- 判定阈值：{_brief(threshold)}",
    ]
    if hint:
        lines.append(f"- 附加提示：{hint}")
    lines.append("【判定要求】")
    if mode == "count":
        lines += [
            "1. 只数本次送审图片中**确实看得见**的商品件数（如叠装堆的层数/件数），"
            "禁止推测画面之外或照片未覆盖的信息。",
            "2. 数不清时（相互叠压、被遮挡、看不清边界、光线过暗）必须返回 \"count\": null，"
            "并在 \"issue\" 里用一句中文说明为什么数不清；绝对禁止猜测、估计或给出区间。",
            "3. 你只需要报件数，**不要判断是否违规**（是否超出阈值由系统按规则计算）。",
            "4. \"confidence\" 为 0~1 的小数，表示本次计数的把握；数不清时应给出低值。",
        ]
    else:
        lines += [
            "1. 只依据本次送审图片中可见的内容判断，禁止推测画面之外或照片未覆盖的信息。",
            "2. 证据不足（看不到、看不清、被遮挡、光线过暗）时必须返回 \"hit\": null 表示无法判断，"
            "并在 \"issue\" 里用一句中文说明无法判断的原因；"
            "不允许猜测，禁止为了给出结论而把不确定判成命中或不命中。",
            "3. \"hit\": true 时，\"issue\" 用一句中文说明具体问题（位置 + 现象），\"bbox\" 给出问题区域。",
            "4. \"hit\": false 时，\"issue\" 与 \"bbox\" 均填 null。",
            "5. \"confidence\" 为 0~1 的小数，表示本次判断的把握；证据不足时应给出低值。",
        ]
    lines += [
        "【坐标基准】",
        f"- 本次送审图片尺寸 {sent_w}×{sent_h} 像素；它取自原图 {orig_w}×{orig_h} 的裁剪区域 "
        f"[x={crop_box[0]}, y={crop_box[1]}, w={crop_box[2]}, h={crop_box[3]}]（缩放系数 {_fmt(scale, 4)}）。",
    ]
    if mode == "count":
        lines.append("- 件数范围就是本次送审图片中可见的整个陈列组，不需要返回坐标。")
    else:
        lines.append("- \"bbox\" 用 [x, y, w, h] 表示，x/y 是**本次送审图片**以左上角为原点的像素坐标，w/h 是宽高；"
                     "不需要换算回原图，直接给送审图坐标即可。")
    lines += [
        "【输出】",
        "只输出一个 JSON 对象（不要代码块、不要任何解释文字）：",
        COUNT_OUTPUT_SCHEMA if mode == "count" else OUTPUT_SCHEMA,
    ]
    return "\n".join(lines)


class OpenAICompatVLM:
    """真实调用：POST ``{base_url}/chat/completions``，要求模型只输出 JSON。"""

    provider = PROVIDER_OPENAI_COMPAT

    def __init__(self, cfg: Any) -> None:
        self.base_url = str(_cfg_field(cfg, "base_url") or "").strip().rstrip("/")
        self.api_key = str(_cfg_field(cfg, "api_key") or "").strip()
        self.model: str | None = str(_cfg_field(cfg, "model") or "").strip() or None
        self.timeout = max(1, _as_int(_cfg_field(cfg, "timeout", 60), 60))
        self.self_consistency_n = max(1, _as_int(_cfg_field(cfg, "self_consistency_n", 1), 1))
        self.min_side = max(1, _as_int(_cfg_field(cfg, "vlm_min_side", MIN_SIDE), MIN_SIDE))
        self.max_side = max(self.min_side, _as_int(_cfg_field(cfg, "vlm_max_side", MAX_SIDE), MAX_SIDE))
        self._use_response_format = True

    # ── 对外接口 ──────────────────────────────────────────────
    def judge(self, img, rule, bbox: list[int] | None = None,
              context: dict | None = None) -> VLMResult:
        try:
            return self._judge(img, rule, bbox, context)
        except Exception as exc:   # 兜底：任何异常都不得中断整批检查
            error = _redact(f"{type(exc).__name__}: {exc}", self.api_key)
            logger.warning("VLM 判定异常（已跳过本项）：%s", error)
            return VLMResult(hit=None, confidence=0.0, issue="模型调用异常，本项未判定", bbox=None,
                             raw={"provider": self.provider, "model": self.model, "error": error})

    def _judge(self, img, rule, bbox: list[int] | None, context: dict | None) -> VLMResult:
        meta = {"provider": self.provider, "model": self.model}
        mode = _observation_mode(rule)
        image = _to_bgr(img)
        if image is None:
            return VLMResult(hit=None, confidence=0.0, issue="图像无法读取，无法判断", bbox=None,
                             raw={**meta, "error": "image_unreadable"})
        crop, crop_box = _crop(image, bbox)
        sent, scale = _resize_for_model(crop, self.min_side, self.max_side)
        try:
            data_url = _encode_data_url(sent)
        except Exception as exc:
            error = _redact(f"{type(exc).__name__}: {exc}", self.api_key)
            return VLMResult(hit=None, confidence=0.0, issue="图片编码失败，本项未判定", bbox=None,
                             raw={**meta, "error": error})

        prompt = _build_prompt(rule, context, sent.shape, crop_box, image.shape, scale, mode)
        temperature = 0.0 if self.self_consistency_n <= 1 else 0.3
        results = [self._attempt(prompt, data_url, sent.shape, crop_box, image.shape,
                                 temperature, mode)
                   for _ in range(self.self_consistency_n)]
        result = _aggregate(results, self.provider, self.model, mode)
        if result.hit and not result.issue:
            # Finding.issue 是必填字段：命中但模型没写说明时补一句占位文案，并在 raw 标注
            title = str(_field(rule, "title", "") or "").strip()
            result.issue = (f"疑似命中「{title}」，模型未给出具体说明，需人工复核" if title
                            else "疑似命中，模型未给出具体说明，需人工复核")
            result.raw["issue_fallback"] = True
        return result

    # ── 单次调用 ──────────────────────────────────────────────
    def _attempt(self, prompt: str, data_url: str, sent_shape: tuple,
                 crop_box: tuple[int, int, int, int], orig_shape: tuple,
                 temperature: float, mode: str = "hit") -> VLMResult:
        system = COUNT_SYSTEM_PROMPT if mode == "count" else SYSTEM_PROMPT
        payload, meta = self._request_json(prompt, data_url, temperature, system)
        base = {
            "provider": self.provider,
            "model": self.model,
            "status": meta.get("status"),
            "temperature": temperature,
            "sent_size": [int(sent_shape[1]), int(sent_shape[0])],
            "crop_box": [int(v) for v in crop_box],
            "orig_size": [int(orig_shape[1]), int(orig_shape[0])],
        }
        if payload is None:
            raw = {**base, "error": meta.get("error")}
            if meta.get("kind") == "parse":
                return VLMResult(hit=None, confidence=0.0, issue="模型返回无法解析", bbox=None, raw=raw)
            return VLMResult(hit=None, confidence=0.0, issue="模型调用失败，本项未判定", bbox=None, raw=raw)

        bbox_raw = _parse_bbox(payload.get("bbox"))
        bbox_out = _map_bbox_to_original(bbox_raw, sent_shape, crop_box, orig_shape) if bbox_raw else None
        raw = {**base, "parsed": payload,
               "bbox_basis": "模型 bbox 以送审（裁剪后）图为基准，已换算回原图坐标"}
        raw_conf = payload.get("confidence", payload.get("conf"))
        if raw_conf is None:
            raw["confidence_missing"] = True
        if bbox_raw is not None and bbox_out is None:
            raw["bbox_unusable"] = bbox_raw
        confidence = 0.5 if raw_conf is None else _coerce_confidence(raw_conf)
        issue = _coerce_issue(payload.get("issue") or payload.get("reason"))

        if mode == "count":
            if "count" not in payload:
                return VLMResult(hit=None, confidence=0.0,
                                 issue="模型返回无法解析（缺少 count 字段）", bbox=None,
                                 raw={**base, "error": "missing count field", "parsed": payload})
            count = _coerce_count(payload.get("count"))
            if count is not None and bbox_out is None:
                # 有件数就该有区域：模型未给坐标时回填送审区域，避免下游结论缺 bbox
                bbox_out = _clamp_box(list(crop_box), int(orig_shape[1]), int(orig_shape[0]))
                raw["bbox_fallback"] = "crop_box"
            return VLMResult(hit=None, confidence=confidence, issue=issue, bbox=bbox_out,
                             count=count, raw={**raw, "observation": "count"})

        if "hit" not in payload:
            return VLMResult(hit=None, confidence=0.0, issue="模型返回无法解析（缺少 hit 字段）",
                             bbox=None,
                             raw={**base, "error": "missing hit field", "parsed": payload})

        hit = _coerce_hit(payload.get("hit"))
        if hit is False:
            issue = None
        if hit and bbox_out is None:
            # 命中但模型未给出可用框：回填送审区域，避免下游 finding 缺 bbox 触发契约违约
            bbox_out = _clamp_box(list(crop_box), int(orig_shape[1]), int(orig_shape[0]))
            raw["bbox_fallback"] = "crop_box"
        return VLMResult(hit=hit, confidence=confidence, issue=issue, bbox=bbox_out, raw=raw)

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _payload(self, prompt: str, data_url: str, temperature: float, use_response_format: bool,
                 system: str = SYSTEM_PROMPT) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]},
            ],
            "temperature": temperature,
            "max_tokens": MAX_TOKENS,
        }
        if use_response_format:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _request_json(self, prompt: str, data_url: str, temperature: float,
                      system: str = SYSTEM_PROMPT) -> tuple[dict | None, dict]:
        meta = {"provider": self.provider, "model": self.model, "endpoint": self._endpoint()}
        if requests is None:
            return None, {**meta, "kind": "network", "error": "未安装 requests，无法发起真实调用"}

        payload = self._payload(prompt, data_url, temperature, self._use_response_format, system)
        last = {**meta, "kind": "network", "error": "未发起请求"}
        attempt = 0
        while attempt < RETRY_TIMES + 1:
            attempt += 1
            try:
                response = requests.post(self._endpoint(), json=payload,
                                         headers=self._headers(), timeout=self.timeout)
            except requests.RequestException as exc:
                error = _redact(f"{type(exc).__name__}: {exc}", self.api_key)
                logger.warning("VLM 请求失败（第 %d/%d 次）：%s", attempt, RETRY_TIMES + 1, error)
                last = {**meta, "kind": "network", "error": error}
                continue

            status = _as_int(getattr(response, "status_code", 0))
            text = _response_text(response)
            body = _redact(text[:400], self.api_key)
            if 200 <= status < 300:
                payload_json = _extract_model_payload(text)
                if payload_json is None:
                    logger.warning("VLM 返回无法解析（status=%s）：%s", status, body[:200])
                    return None, {**meta, "kind": "parse", "status": status,
                                  "error": f"模型返回无法解析：{body[:200]}"}
                return payload_json, {**meta, "kind": "ok", "status": status}

            last = {**meta, "kind": "http", "status": status, "error": f"HTTP {status}: {body[:200]}"}
            if status == 400 and payload.get("response_format"):
                # 部分兼容端点不支持 response_format：去掉后重试一次
                self._use_response_format = False
                payload = self._payload(prompt, data_url, temperature, False, system)
                logger.info("VLM 端点不支持 response_format，已自动降级重试")
                continue
            if status in (401, 403, 404, 422):
                logger.warning("VLM 请求被拒绝（status=%s），不再重试：%s", status, body[:160])
                break
            logger.warning("VLM 请求失败（第 %d/%d 次，status=%s）", attempt, RETRY_TIMES + 1, status)
        return None, last


def _response_text(response: Any) -> str:
    try:
        return str(response.text or "")
    except Exception:
        return ""


def _aggregate(results: list[VLMResult], provider: str, model: str | None,
               mode: str = "hit") -> VLMResult:
    """自一致性采样汇总：不一致时置信度压到 0.5 以下，交由引擎判为疑似（ADR-0004 T3）。"""
    if not results:
        return VLMResult(hit=None, confidence=0.0, issue="无有效采样结果", bbox=None,
                         raw={"provider": provider, "model": model, "error": "no_samples"})
    if len(results) == 1:
        return results[0]
    if mode == "count":
        return _aggregate_counts(results, provider, model)

    hits = [r.hit for r in results]
    confidences = [float(r.confidence) for r in results]
    mean_conf = sum(confidences) / len(confidences)
    consistent = len(set(hits)) == 1
    raw = {"provider": provider, "model": model,
           "self_consistency": {"n": len(results), "hits": hits, "consistent": consistent,
                                "confidences": [round(c, 4) for c in confidences]},
           "samples": [r.raw for r in results]}
    if consistent:
        best = max(results, key=lambda r: r.confidence)
        return VLMResult(hit=hits[0], confidence=round(min(0.95, mean_conf), 4),
                         issue=best.issue, bbox=best.bbox, raw=raw)

    counts = Counter(hits)
    top, top_n = counts.most_common(1)[0]
    hit = top if top_n * 2 > len(hits) else None
    group = [r for r in results if r.hit == hit] if hit is not None else []
    best = max(group, key=lambda r: r.confidence) if group else None
    note = "多次采样结果不一致"
    if best is not None and best.issue:
        issue = f"{best.issue}（{note}，转人工复核）"
    elif hit is None:
        issue = f"{note}（{hits}），无法判断"
    else:
        issue = f"疑似问题（{note}），转人工复核"
    raw["self_consistency"]["majority"] = hit
    return VLMResult(hit=hit, confidence=round(min(CONF_INCONSISTENT, mean_conf), 4), issue=issue,
                     bbox=best.bbox if best else None, raw=raw)


def _aggregate_counts(results: list[VLMResult], provider: str, model: str | None) -> VLMResult:
    """计数模式的多样本汇总：取中位件数；件数不一致时压置信度（引擎仍会再判一次疑似）。"""
    counts = [r.count for r in results if r.count is not None]
    confidences = [float(r.confidence) for r in results]
    mean_conf = sum(confidences) / len(confidences)
    best = max(results, key=lambda r: r.confidence if r.issue else -1.0)
    consistent = len(set(counts)) <= 1
    raw = {"provider": provider, "model": model, "observation": "count",
           "self_consistency": {"n": len(results), "counts": [r.count for r in results],
                                "consistent": consistent,
                                "confidences": [round(c, 4) for c in confidences]},
           "samples": [r.raw for r in results]}
    if not counts:
        return VLMResult(hit=None, confidence=0.0, issue=best.issue or "模型未给出件数", bbox=None,
                         raw=raw)
    count = int(statistics.median(counts))
    confidence = mean_conf if consistent else min(CONF_INCONSISTENT, mean_conf)
    issue = best.issue if best.issue else None
    if not consistent and issue:
        issue = f"{issue}（多次采样件数不一致 {counts}）"
    elif not consistent:
        issue = f"多次采样件数不一致（{counts}）"
    bbox = max((r for r in results if r.bbox is not None), key=lambda r: r.confidence,
               default=None)
    return VLMResult(hit=None, confidence=round(confidence, 4), issue=issue,
                     bbox=bbox.bbox if bbox else None, count=count, raw=raw)


# ────────────────────────────── 工厂 ──────────────────────────────

def get_client(cfg: Any = None) -> VLMClient:
    """按配置选择 provider：``mock`` → MockVLM（零网络）；否则 → OpenAICompatVLM。

    ``openai_compat`` 缺少 ``base_url``/``model``/``api_key``（或未安装 requests）时
    **降级回 MockVLM 并说明原因**，保证任何环境下都能跑通链路（ADR-0005）。
    """
    if cfg is None:
        try:
            from .config import get_settings
            cfg = get_settings()
        except Exception as exc:
            logger.warning("读取配置失败（%s），降级为 MockVLM（演示模式，离线占位）", _redact(exc))
            return MockVLM()

    provider = str(_cfg_field(cfg, "provider", PROVIDER_MOCK) or PROVIDER_MOCK).strip().lower()
    api_key = str(_cfg_field(cfg, "api_key", "") or "").strip()
    is_mock = _cfg_field(cfg, "is_mock", None)
    if is_mock is None:
        is_mock = provider != PROVIDER_OPENAI_COMPAT or not api_key
    if is_mock:
        if provider == PROVIDER_OPENAI_COMPAT and not api_key:
            logger.info("VLM provider=openai_compat 但未提供 API Key，降级为 MockVLM（演示模式，离线占位）")
        else:
            logger.debug("VLM provider=%s → 使用离线占位 MockVLM（不发起任何网络请求）", provider)
        return MockVLM()

    missing = [name for name, value in (("VLM_BASE_URL", _cfg_field(cfg, "base_url", "")),
                                        ("VLM_MODEL", _cfg_field(cfg, "model", "")))
               if not str(value or "").strip()]
    if missing:
        logger.warning("openai_compat 配置不完整（缺少 %s），已降级为 MockVLM（演示模式）；请检查 .env",
                       "、".join(missing))
        return MockVLM()
    if requests is None:
        logger.warning("未安装 requests，无法发起真实调用，已降级为 MockVLM（演示模式）")
        return MockVLM()
    return OpenAICompatVLM(cfg)


__all__ = [
    "VLMResult", "VLMClient", "MockVLM", "OpenAICompatVLM", "get_client",
    "PROVIDER_MOCK", "PROVIDER_OPENAI_COMPAT", "MOCK_PREFIX",
]
