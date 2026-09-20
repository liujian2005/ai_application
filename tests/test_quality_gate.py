"""F01 照片有效性门控单测：24 块位置映射、目标级质量、dHash 去重、高光溢出（过曝）判据。

优先用 `.research/store*.jpg` 真实素材（存在时）；缺失则退化为合成图，保证测试可离线跑。
所有读图都走 bytes + imdecode：cv2.imread 在 Windows 上读不了中文路径。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.quality_gate import (  # noqa: E402  (需先补 sys.path)
    DEFAULT_TH,
    TILE_COLS,
    TILE_ROWS,
    analyze_photo,
    dhash,
    hamming,
    status_for_bbox,
)

RESEARCH = ROOT / ".research"
REAL_PHOTOS = [RESEARCH / f"store{i}.jpg" for i in (1, 2, 3, 4)]
ALL_REASONS = {"模糊", "略糊", "过暗", "偏暗", "过曝", "高光溢出", "无细节", "低对比"}


def _imread(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)


def _synthetic(width: int = 600, height: int = 400, seed: int = 7, blob: tuple[int, int] = (260, 60)) -> np.ndarray:
    """合成一张有纹理的亮图：条纹提供高频细节，深色方块按 blob 位置改变低频结构。

    条纹取 200 而**不是**纯白：L≥245 的像素会命中 PH-002 的高光溢出判据（`highlight_ratio`），
    纯白条纹那正是改造后应有的行为，但这里要的是「一张有纹理的普通照片」——
    所以夹具不掺会被判为溢出/死白的结构（那种图由 `_blown()` / `_mild_highlight()` 单独造）。
    """
    rng = np.random.default_rng(seed)
    img = cv2.add(np.full((height, width, 3), (140, 130, 120), np.uint8),
                  rng.integers(0, 60, size=(height, width, 3), dtype=np.uint8))
    for i in range(0, width, 40):
        cv2.line(img, (i, 0), (i, height), (200, 200, 200), 3)
    cv2.rectangle(img, blob, (blob[0] + 140, blob[1] + 120), (20, 20, 20), -1)
    return img


def _checkerboard(width: int = 600, height: int = 400, cell: int = 40) -> np.ndarray:
    """深色高对比棋盘（0 / 80）：对比度很高但没有任何高光 → 不该被判过曝。"""
    yy, xx = np.mgrid[0:height, 0:width]
    values = np.where(((yy // cell) + (xx // cell)) % 2 == 0, 0, 80).astype(np.uint8)
    return cv2.cvtColor(values, cv2.COLOR_GRAY2BGR)


def _blown(width: int = 600, height: int = 400) -> np.ndarray:
    """合成「过曝」图：大面积像素饱和（L≈252），只留一条深色竖带提供少量结构。"""
    img = np.full((height, width, 3), 252, np.uint8)
    cv2.rectangle(img, (0, 0), (60, height), (50, 50, 50), -1)
    return img


def _mild_highlight(width: int = 600, height: int = 400) -> np.ndarray:
    """5px 宽的高亮横带（灰度 240：L≈241，未到 245）+ 深色噪声底：

    带心各行的 3×3 邻域是平的 → `highlight_flat_ratio` ≈ 6%，落在 warn(0.04) 与 fail(0.08)
    之间；`highlight_ratio` 应为 0（没到硬溢出）。
    """
    rng = np.random.default_rng(17)
    img = cv2.add(np.full((height, width, 3), (60, 60, 60), np.uint8),
                  rng.integers(0, 40, size=(height, width, 3), dtype=np.uint8))
    for i in range(0, height, 50):
        img[i:i + 5, :] = 240
    return img


def _partial_blown(period: int = 100, band: int = 15) -> np.ndarray:
    """每条 100px 里有 15px 是「亮且平」的饱和带（≈15% 溢出）：

    旧亮侧判据（`over_ratio` > 0.40、`mean_lum` > 225）看不见它，新判据（> 0.10）该看见。
    """
    img = _synthetic(600, 400)
    for i in range(0, img.shape[0], period):
        img[i:i + band, :] = 252
    return img


def _highlight_off() -> dict[str, float]:
    """关掉高光溢出判据 = 改造前的亮侧口径（只用来做对照）。"""
    return {"highlight_fail": 9e9, "highlight_warn": 9e9,
            "highlight_flat_fail": 9e9, "highlight_flat_warn": 9e9}


def _sample(index: int) -> np.ndarray:
    """第 index 张样本：真实照片优先，没有就用合成图（不同 index 必为不同图）。"""
    real = [p for p in REAL_PHOTOS if p.exists()]
    if real:
        img = _imread(real[index % len(real)])
        if img is not None:
            return img
    return _synthetic(seed=index + 1, blob=(80 + 200 * index, 40 + 40 * index))


# ① 24 块 tile 的 key / region 映射稳定且无重复
def test_tile_grid_mapping_is_stable_and_unique():
    img = _sample(0)
    height, width = img.shape[:2]

    first = analyze_photo(img, "全景")
    second = analyze_photo(img, "全景")

    assert len(first.tiles) == TILE_COLS * TILE_ROWS == 24

    keys = [t.key for t in first.tiles]
    assert len(set(keys)) == 24, f"key 重复：{keys}"
    assert keys == [f"r{r}c{c}" for r in range(TILE_ROWS) for c in range(TILE_COLS)]

    regions = [t.region for t in first.tiles]
    assert len(set(regions)) == 24, f"region 重复：{regions}"
    assert regions == [t.region for t in second.tiles]          # 位置名映射稳定（与图像内容无关）
    assert len({t.key for t in second.tiles} - set(keys)) == 0

    anchors = {"左", "中左", "中右", "右", "上", "中上", "中下", "下"}
    assert all(any(a in region for region in regions) for a in anchors), "位置名应覆盖纵向 4 档 × 横向 4 个基准名"

    for tile in first.tiles:
        x, y, w, h = tile.bbox
        assert w > 0 and h > 0
        assert x >= 0 and y >= 0 and x + w <= width and y + h <= height, tile.bbox
        assert tile.status in {"ok", "warn", "fail"}
        assert set(tile.reasons) <= ALL_REASONS

    assert sum(t.bbox[2] * t.bbox[3] for t in first.tiles) == width * height, "24 块应完整覆盖画面且不重叠"
    assert first.ok + first.warn + first.fail == 24
    assert (first.ok, first.warn, first.fail) == (second.ok, second.warn, second.fail)
    assert [t.status for t in first.tiles] == [t.status for t in second.tiles]


# ② 目标落在 fail 区域 → status_for_bbox 返回 fail（目标级质量，而非"全图最好的一块"）
def test_status_for_bbox_uses_target_region_not_whole_photo():
    img = _synthetic(600, 400)
    img[300:400, 400:600] = 0                        # 右下角人为做成"过暗 + 无细节"
    quality = analyze_photo(img, "全景")

    fail_tiles = [t for t in quality.tiles if t.status == "fail"]
    assert fail_tiles, "人为构造的过暗区域应至少产生一块 fail"

    x, y, w, h = fail_tiles[-1].bbox                 # 右下角那块
    target_in_fail = [x + w // 4, y + h // 4, max(1, w // 2), max(1, h // 2)]
    assert status_for_bbox(quality, target_in_fail) == "fail"

    ox, oy, ow, oh = next(t for t in quality.tiles if t.status == "ok").bbox
    target_in_ok = [ox + ow // 4, oy + oh // 4, max(1, ow // 2), max(1, oh // 2)]
    assert status_for_bbox(quality, target_in_ok) == "ok"

    # 同一张照片、同样大小的目标，落在不同区域得到不同可判结论 → 目标级评估生效
    assert status_for_bbox(quality, target_in_fail) != status_for_bbox(quality, target_in_ok)

    assert status_for_bbox(quality, [-80, -80, 40, 40]) == "fail"     # 目标完全在画面外
    assert status_for_bbox(quality, []) == "fail"


# ③ dHash：同一图不同 JPEG 质量距离 < 5；不同图距离 ≥ 5
def test_dhash_survives_jpeg_recompression_and_separates_photos():
    photos = [_sample(0), _sample(1)]

    for img in photos:
        base = dhash(img)
        assert 0 <= base < 2**64, "dhash 必须是 64 位整数"
        for quality in (30, 55, 95):
            ok, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            assert ok
            recompressed = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            assert hamming(base, dhash(recompressed)) < 5, f"JPEG q{quality} 重压缩后距离过大"

    assert hamming(dhash(photos[0]), dhash(photos[1])) >= 5, "不同照片被误判为重复"
    assert hamming(dhash(photos[0]), dhash(photos[0])) == 0


def test_thresholds_are_overridable():
    img = _synthetic(600, 400)
    img[200:400, :] = 12                             # 下半部整片过暗

    strict = analyze_photo(img, "全景")
    assert strict.fail > 0 and strict.status == "fail"

    lenient = analyze_photo(
        img,
        "全景",
        {
            "blur_fail": -1, "blur_warn": -1, "dark_fail": -1, "dark_warn": -1,
            "bright_fail": 999, "contrast_fail": -1, "contrast_warn": -1,
            "under_ratio_fail": 2.0, "over_ratio_fail": 2.0,
            "highlight_fail": 9.0, "highlight_warn": 9.0,
            "highlight_flat_fail": 9.0, "highlight_flat_warn": 9.0,
        },
    )
    assert lenient.fail == 0 and lenient.status == "ok"


# ④ 过曝：大面积像素饱和 → 判「过曝」，且新字段给出对应指标
def test_overexposed_photo_is_flagged():
    quality = analyze_photo(_blown(), "全景")

    over = [tile for tile in quality.tiles if "过曝" in tile.reasons]
    assert len(over) >= 8, f"大面积饱和应让多块判过曝，实际 {len(over)} 块"
    assert quality.status == "fail"

    worst = max(quality.tiles, key=lambda tile: tile.highlight_ratio)
    assert worst.highlight_ratio > DEFAULT_TH["highlight_fail"], worst
    assert worst.highlight_flat_ratio > DEFAULT_TH["highlight_flat_fail"], worst

    # 旧亮侧判据（平均亮度 / 溢出像素占比）保留为辅助判据：关掉新键后仍照样判过曝
    legacy = analyze_photo(_blown(), "全景", _highlight_off())
    assert [tile for tile in legacy.tiles if "过曝" in tile.reasons], "辅助判据被删掉了？"


# ⑤ 新判据能看见「旧亮侧判据看不见」的过曝（本次改造的动机，标定结论的单测版本）
def test_highlight_criterion_catches_what_legacy_brightness_keys_miss():
    img = _partial_blown()

    quality = analyze_photo(img, "全景")
    assert len([t for t in quality.tiles if "过曝" in t.reasons]) >= 8
    assert quality.status == "fail"

    # 改造前口径（只有 mean_lum 亮侧 225 / over_ratio 0.40）看不见这种「15% 溢出、平均亮度不高」的照片
    legacy = analyze_photo(img, "全景", _highlight_off())
    assert not [t for t in legacy.tiles if "过曝" in t.reasons], "旧口径不该看见这一档（对照）"
    assert legacy.status != "fail"


# ⑥ 正常图 / 深色图 → 不判过曝（新判据不许误伤）
def test_normal_and_dark_photos_are_not_flagged_as_overexposed():
    for img in (_synthetic(600, 400, seed=3),
                _synthetic(600, 400, seed=11, blob=(100, 200))):
        quality = analyze_photo(img, "全景")
        assert not [t for t in quality.tiles if "过曝" in t.reasons], "正常图被误判过曝"
        assert max(t.highlight_ratio for t in quality.tiles) <= DEFAULT_TH["highlight_fail"]

    for img, name in ((_synthetic(600, 400) * 0.30, "深色"),
                      (_checkerboard(), "深色高对比棋盘")):
        quality = analyze_photo(img.astype(np.uint8) if img.dtype != np.uint8 else img, "全景")
        assert not [t for t in quality.tiles if "过曝" in t.reasons], f"{name}图被误判过曝"
        assert max(t.highlight_flat_ratio for t in quality.tiles) == 0.0, "深色图不该有死白区"


# ⑦ 「亮但未硬截断」只落警告档，文案是「高光溢出」而不是「过曝」
def test_mild_highlight_gets_warn_reason_not_fail():
    quality = analyze_photo(_mild_highlight(), "全景")

    warned = [tile for tile in quality.tiles if "高光溢出" in tile.reasons]
    assert warned, "L≈240 且无纹理的亮带应落警告档"
    assert all(tile.status == "warn" for tile in warned)
    assert all("过曝" not in tile.reasons for tile in warned)
    assert max(tile.highlight_ratio for tile in quality.tiles) == 0.0   # 没到 245，不算硬溢出
    assert quality.status == "warn"                                     # 局部警告，不整图否决
    assert "高光溢出" in ALL_REASONS


# ⑧ 两个新字段按 tile 正确填充（与手算一致，且旧报告缺字段时按 0.0 解析）
def test_tile_highlight_fields_match_manual_computation():
    img = _synthetic(600, 400, seed=5)
    quality = analyze_photo(img, "全景")

    for tile in quality.tiles:
        assert isinstance(tile.highlight_ratio, float) and 0.0 <= tile.highlight_ratio <= 1.0
        assert isinstance(tile.highlight_flat_ratio, float) and 0.0 <= tile.highlight_flat_ratio <= 1.0

    tile = quality.tiles[13]
    x, y, w, h = tile.bbox
    lum = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    mean = cv2.boxFilter(lum, -1, (3, 3), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    square = cv2.boxFilter(lum * lum, -1, (3, 3), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    std = np.sqrt(np.maximum(square - mean * mean, 0.0))
    assert abs(tile.highlight_ratio - round(float((lum >= 245).mean()), 3)) < 1e-9
    assert abs(tile.highlight_flat_ratio
               - round(float(((lum >= 225) & (std < 6.0)).mean()), 3)) < 1e-9

    # 向后兼容：旧报告的 tile 缺这两个字段时按 0.0 解析
    legacy = {"region": "上左", "key": "r0c0", "bbox": [0, 0, 10, 10], "status": "ok",
              "reasons": [], "blur": 100.0, "mean_lum": 120.0, "contrast": 30.0,
              "under_ratio": 0.0, "over_ratio": 0.0}
    from agent.contract import Tile  # noqa: PLC0415  (仅此处需要契约模型)

    parsed = Tile(**legacy)
    assert parsed.highlight_ratio == 0.0 and parsed.highlight_flat_ratio == 0.0
