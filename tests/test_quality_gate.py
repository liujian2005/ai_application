"""F01 照片有效性门控单测：24 块位置映射、目标级质量、dHash 去重。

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
    TILE_COLS,
    TILE_ROWS,
    analyze_photo,
    dhash,
    hamming,
    status_for_bbox,
)

RESEARCH = ROOT / ".research"
REAL_PHOTOS = [RESEARCH / f"store{i}.jpg" for i in (1, 2, 3, 4)]
ALL_REASONS = {"模糊", "略糊", "过暗", "偏暗", "过曝", "无细节", "低对比"}


def _imread(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)


def _synthetic(width: int = 600, height: int = 400, seed: int = 7, blob: tuple[int, int] = (260, 60)) -> np.ndarray:
    """合成一张有纹理的亮图：条纹提供高频细节，深色方块按 blob 位置改变低频结构。"""
    rng = np.random.default_rng(seed)
    img = cv2.add(np.full((height, width, 3), (140, 130, 120), np.uint8),
                  rng.integers(0, 60, size=(height, width, 3), dtype=np.uint8))
    for i in range(0, width, 40):
        cv2.line(img, (i, 0), (i, height), (255, 255, 255), 3)
    cv2.rectangle(img, blob, (blob[0] + 140, blob[1] + 120), (20, 20, 20), -1)
    return img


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
        },
    )
    assert lenient.fail == 0 and lenient.status == "ok"
