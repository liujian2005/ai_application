"""detect 单测：机位归一化 / 规则路由 / 默认 tile / 目标定位（含不编造坐标的红线）。

契约见 docs/prd/00-foundation/模块接口与实现约定.md §5。
`agent/rules.py`（tickets 05）可能尚未落地，故这里用注入的假 RuleSet 覆盖路由逻辑。
"""
from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import cv_checks as cv          # noqa: E402
from agent import detect as dt             # noqa: E402
from agent.contract import Camera          # noqa: E402

RNG = np.random.default_rng(20260920)
W, H = 800, 600
TILE_COLS, TILE_ROWS = 6, 4
ALL_CAMERAS = [c.value for c in Camera if c is not Camera.UNSPECIFIED]


# ────────────────────────────── 合成图 / 假对象 ──────────────────────────────
def canvas(w: int = W, h: int = H, bg: int = 200, noise: float = 4.0) -> np.ndarray:
    img = np.full((h, w, 3), bg, np.uint8)
    if noise:
        img = np.clip(img.astype(np.int16) + RNG.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def shelf(centers, top: int = 360, width: int = 90, height: int = 110) -> np.ndarray:
    img = canvas()
    for c in centers:
        x = int(c - width / 2)
        cv2.rectangle(img, (x, top), (x + width, top + height), (70,) * 3, -1)
    return img


class FakeRule:
    def __init__(self, rid: str, cameras=(), min_px: int = 40, title: str | None = None):
        self.id = rid
        self.cameras = tuple(cameras)
        self.title = title or rid
        self.applicable = {"min_px_per_item": min_px}


class FakeRuleSet:
    def __init__(self, rules):
        self.rules = tuple(rules)
        self.version = "test"

    def for_camera(self, camera: str):
        return [r for r in self.rules if camera in r.cameras]


class OnlyForCameraRuleSet:
    """只有 for_camera、没有 rules 的实现（契约允许的最小实现）。"""

    def __init__(self, rules):
        self._rules = tuple(rules)

    def for_camera(self, camera: str):
        return [r for r in self._rules if camera in r.cameras]


class BrokenForCameraRuleSet:
    def __init__(self, rules):
        self.rules = tuple(rules)

    def for_camera(self, camera: str):
        raise RuntimeError("rule lib not ready")


class FakeVLMResult:
    def __init__(self, bbox=None, confidence: float = 0.8, hit=True):
        self.bbox = bbox
        self.confidence = confidence
        self.hit = hit


class FakeVLM:
    def __init__(self, result):
        self.provider = "mock"
        self._result = result
        self.calls = []

    def judge(self, img, rule, bbox=None, context=None):
        self.calls.append((rule.id, bbox, context))
        return self._result


class MinimalSignatureVLM:
    """只实现 judge(img, rule) 的对象：detect 必须能降级调用。"""

    def judge(self, img, rule):
        return FakeVLMResult([120, 340, 100, 100], 0.6)


class ExplodingVLM:
    def judge(self, img, rule, bbox=None, context=None):
        raise RuntimeError("network down")


def _in_bounds(bbox, w: int = W, h: int = H) -> bool:
    x, y, bw, bh = bbox
    return 0 <= x and 0 <= y and bw > 0 and bh > 0 and x + bw <= w and y + bh <= h


# ────────────────────────────── 机位归一化 ──────────────────────────────
def test_normalize_camera_none_and_blank():
    assert dt.normalize_camera(None) == "未指定"
    assert dt.normalize_camera("") == "未指定"
    assert dt.normalize_camera("   ") == "未指定"
    assert dt.normalize_camera(12345) == "未指定"
    assert dt.normalize_camera("某个不存在的机位") == "未指定"


def test_normalize_camera_case_and_separator_insensitive():
    assert dt.normalize_camera(" 挂装正面 ") == "挂装正面"
    assert dt.normalize_camera("HANG_FRONT") == "挂装正面"
    assert dt.normalize_camera("hang-front") == "挂装正面"
    assert dt.normalize_camera("hang front") == "挂装正面"
    assert dt.normalize_camera("PriceTag") == "价签近景"
    assert dt.normalize_camera("OVERVIEW") == "全景"


def test_normalize_camera_aliases_and_enum():
    assert dt.normalize_camera("正面挂装") == "挂装正面"
    assert dt.normalize_camera("价签") == "价签近景"
    assert dt.normalize_camera("消防通道") == "通道与消防"
    assert dt.normalize_camera("中岛") == "叠装中岛"
    assert dt.normalize_camera("鞋包") == "鞋包配件"
    assert dt.normalize_camera("橱窗") == "橱窗模特"
    for cam in Camera:
        assert dt.normalize_camera(cam) == cam.value
        assert dt.normalize_camera(cam.value) == cam.value


def test_normalize_camera_only_returns_enum_values():
    valid = {c.value for c in Camera}
    for raw in [None, "", "挂装正面", "HANG_FRONT", "xx", "全景照", "通道", "配件"]:
        assert dt.normalize_camera(raw) in valid


# ────────────────────────────── 默认 tile 区域 ──────────────────────────────
def _parse(key: str) -> tuple[int, int]:
    assert key[0] == "r" and "c" in key
    r_text, c_text = key[1:].split("c", 1)
    return int(r_text), int(c_text)


def test_regions_for_camera_all_nine_cameras_valid_keys():
    for cam in ALL_CAMERAS:
        keys = dt.regions_for_camera(cam)
        assert keys, f"{cam} 的默认区域不能为空"
        assert len(keys) == len(set(keys)), f"{cam} 出现重复 tile key"
        for key in keys:
            assert key in dt._VALID_KEYS
            assert key == f"r{key[1]}c{key[3]}"
            r, c = _parse(key)
            assert 0 <= r < TILE_ROWS and 0 <= c < TILE_COLS


def test_regions_for_camera_expected_bands():
    assert dt.regions_for_camera("全景") == [f"r{r}c{c}" for r in range(TILE_ROWS) for c in range(TILE_COLS)]

    rows_of = lambda cam: {_parse(k)[0] for k in dt.regions_for_camera(cam)}      # noqa: E731
    cols_of = lambda cam: {_parse(k)[1] for k in dt.regions_for_camera(cam)}      # noqa: E731

    assert rows_of("挂装正面") <= {1, 2}            # 中上部
    assert cols_of("挂装正面") == set(range(TILE_COLS))
    assert rows_of("挂装近景") <= {1, 2}
    assert rows_of("侧挂区") <= {0, 1, 2}
    assert rows_of("叠装中岛") == {2, 3}            # 中下部
    assert rows_of("鞋包配件") == {2, 3}            # 中下部
    assert rows_of("价签近景") <= {1, 2}            # 中部
    assert cols_of("价签近景") <= {1, 2, 3, 4}
    assert rows_of("通道与消防") == {3}            # 下部两侧
    assert cols_of("通道与消防") <= {0, 1, 4, 5}
    assert rows_of("橱窗模特")


def test_regions_for_camera_unknown_falls_back_to_default_band():
    fallback = dt.regions_for_camera("不存在")
    assert fallback == dt.regions_for_camera(None) == dt.regions_for_camera("未指定")
    assert fallback


# ────────────────────────────── 规则路由 ──────────────────────────────
def _ruleset():
    return FakeRuleSet([
        FakeRule("PH-001", cameras=[]),                     # 任意机位
        FakeRule("HG-003", cameras=["挂装正面", "侧挂区"]),
        FakeRule("HG-001", cameras=["挂装近景", "挂装正面"]),
        FakeRule("DP-002", cameras=["叠装中岛", "全景"]),
        FakeRule("CS-005", cameras=[]),                     # 任意机位
    ])


def test_rules_for_camera_matches_cameras_and_any_camera():
    ids = [r.id for r in dt.rules_for_camera("挂装正面", _ruleset())]
    assert ids == ["PH-001", "HG-003", "HG-001", "CS-005"]
    ids = [r.id for r in dt.rules_for_camera("叠装中岛", _ruleset())]
    assert ids == ["PH-001", "DP-002", "CS-005"]


def test_rules_for_camera_normalizes_before_matching():
    assert [r.id for r in dt.rules_for_camera("HANG_FRONT", _ruleset())] == ["PH-001", "HG-003", "HG-001", "CS-005"]


def test_rules_for_camera_unspecified_keeps_only_any_camera_rules():
    ids = [r.id for r in dt.rules_for_camera("不存在", _ruleset())]
    assert ids == ["PH-001", "CS-005"]


def test_rules_for_camera_with_minimal_ruleset():
    ruleset = OnlyForCameraRuleSet([FakeRule("HG-003", ["挂装正面"])])
    assert [r.id for r in dt.rules_for_camera("挂装正面", ruleset)] == ["HG-003"]
    assert dt.rules_for_camera("叠装中岛", ruleset) == []


def test_rules_for_camera_falls_back_when_for_camera_raises():
    ids = [r.id for r in dt.rules_for_camera("挂装正面", BrokenForCameraRuleSet([
        FakeRule("PH-001", []), FakeRule("HG-003", ["挂装正面"]),
    ]))]
    assert ids == ["PH-001", "HG-003"]


def test_rules_for_camera_none_ruleset():
    assert dt.rules_for_camera("挂装正面", None) == []


def test_rules_for_camera_never_mutates_ruleset():
    ruleset = _ruleset()
    before = [r.id for r in ruleset.rules]
    dt.rules_for_camera("挂装正面", ruleset)
    assert [r.id for r in ruleset.rules] == before


# ────────────────────────────── 目标尺寸前置条件 ──────────────────────────────
def test_target_px_ok_uses_shorter_side():
    assert dt.target_px_ok([0, 0, 200, 60], 60) is True
    assert dt.target_px_ok([0, 0, 200, 40], 60) is False
    assert dt.target_px_ok([10, 10, 60, 200], 60) is True
    assert dt.target_px_ok([0, 0, 0, 100], 50) is False
    assert dt.target_px_ok(None, 10) is False
    assert dt.target_px_ok([0, 0], 10) is False
    assert dt.target_px_ok([0, 0, "x", 10], 5) is False


# ────────────────────────────── 目标定位 ──────────────────────────────
def test_locate_targets_no_fabrication_on_blank_image():
    blank = canvas()
    assert dt.locate_targets(blank, "鞋包配件", FakeRule("SH-003", ["鞋包配件"])) == []
    assert dt.locate_targets(blank, "挂装正面", FakeRule("HG-003", ["挂装正面"])) == []
    assert dt.locate_targets(blank, "叠装中岛", FakeRule("DP-001", ["叠装中岛"])) == []


def test_locate_targets_rules_without_heuristic_return_empty():
    img = shelf([160, 300, 440, 580])
    # 价签/语义/人工类规则没有可靠的定位能力 → 返回 []，由引擎按整帧或 VLM 处理
    for rid, cam in [("PT-003", "价签近景"), ("CS-003", "通道与消防"), ("MD-004", "橱窗模特"), ("PH-001", "全景")]:
        assert dt.locate_targets(img, cam, FakeRule(rid, [cam])) == []


def test_locate_targets_items_evenly_spaced():
    img = shelf([160 + i * 150 for i in range(4)])
    targets = dt.locate_targets(img, "鞋包配件", FakeRule("SH-003", ["鞋包配件"], min_px=50))
    assert len(targets) >= 3
    for t in targets:
        assert set(t) == {"bbox", "label", "confidence"}
        assert _in_bounds(t["bbox"])
        assert 0.0 <= t["confidence"] <= 1.0
        assert isinstance(t["label"], str) and t["label"]
    centers = [(b["bbox"][0] + b["bbox"][2] / 2, b["bbox"][1] + b["bbox"][3] / 2) for b in targets]
    assert cv.even_spacing_of_points(centers)["verdict"] == cv.VERDICT_EVEN


def test_locate_targets_items_uneven_flagged_by_spacing_check():
    img = shelf([160, 300, 440, 740])
    targets = dt.locate_targets(img, "鞋包配件", FakeRule("SH-003", ["鞋包配件"]))
    centers = [(b["bbox"][0] + b["bbox"][2] / 2, b["bbox"][1] + b["bbox"][3] / 2) for b in targets]
    assert len(centers) >= 3
    assert cv.even_spacing_of_points(centers)["verdict"] == cv.VERDICT_UNEVEN


def test_locate_targets_blobs_for_stack_rule():
    img = canvas()
    for i in range(3):
        x = 100 + i * 220
        cv2.rectangle(img, (x, 380), (x + 150, 500), (80,) * 3, -1)
    targets = dt.locate_targets(img, "叠装中岛", FakeRule("DP-001", ["叠装中岛"]))
    assert len(targets) >= 2
    assert all(_in_bounds(t["bbox"]) for t in targets)


def test_locate_targets_group_rule_returns_rack_band():
    img = canvas()
    cv2.rectangle(img, (0, 120), (W, 128), (60,) * 3, -1)
    for i in range(8):
        x = 30 + i * 95
        cv2.rectangle(img, (x, 132), (x + 70, 470), (90,) * 3, -1)
    targets = dt.locate_targets(img, "挂装正面", FakeRule("HG-003", ["挂装正面"]))
    assert len(targets) == 1
    bbox = targets[0]["bbox"]
    assert _in_bounds(bbox)
    assert bbox[0] <= 60 and bbox[0] + bbox[2] >= 720      # 覆盖整组挂装
    assert cv.spacing_evenness(img, bbox, {"min_samples": 4})["verdict"] == cv.VERDICT_EVEN


def test_locate_targets_prefers_vlm_bbox_for_group_rule():
    img = canvas()
    vlm = FakeVLM(FakeVLMResult([100, 100, 200, 150], 0.8))
    targets = dt.locate_targets(img, "挂装正面", FakeRule("HG-003", ["挂装正面"]), vlm=vlm)
    assert targets == [{"bbox": [100, 100, 200, 150], "label": "HG-003", "confidence": 0.8}]
    assert vlm.calls and vlm.calls[0][2]["camera"] == "挂装正面"


def test_locate_targets_clips_vlm_bbox_into_image():
    img = canvas()
    targets = dt.locate_targets(img, "挂装正面", FakeRule("HG-003", ["挂装正面"]),
                               vlm=FakeVLM(FakeVLMResult([700, 500, 400, 300], 0.7)))
    assert targets and targets[0]["bbox"] == [700, 500, 100, 100]
    assert all(_in_bounds(t["bbox"]) for t in targets)


def test_locate_targets_ignores_invalid_vlm_bbox():
    img = shelf([160, 300, 440, 580])
    rule = FakeRule("SH-003", ["鞋包配件"])
    targets = dt.locate_targets(img, "鞋包配件", rule,
                               vlm=FakeVLM(FakeVLMResult([0, 0, 0, 0], 0.9)))
    assert targets and all(_in_bounds(t["bbox"]) for t in targets)
    assert len(targets) >= 3          # 退回启发式多目标


def test_locate_targets_vlm_failure_falls_back_to_heuristic():
    img = shelf([160, 300, 440, 580])
    targets = dt.locate_targets(img, "鞋包配件", FakeRule("SH-003", ["鞋包配件"]), vlm=ExplodingVLM())
    assert len(targets) >= 3
    assert dt.locate_targets(canvas(), "挂装正面", FakeRule("HG-003", ["挂装正面"]),
                            vlm=ExplodingVLM()) == []


def test_locate_targets_with_minimal_vlm_signature():
    targets = dt.locate_targets(canvas(), "挂装正面", FakeRule("HG-003", ["挂装正面"]),
                               vlm=MinimalSignatureVLM())
    assert targets == [{"bbox": [120, 340, 100, 100], "label": "HG-003", "confidence": 0.6}]


def test_locate_targets_items_use_vlm_box_when_heuristic_finds_nothing():
    targets = dt.locate_targets(canvas(), "鞋包配件", FakeRule("SH-003", ["鞋包配件"]),
                               vlm=FakeVLM(FakeVLMResult([120, 340, 100, 100], 0.55)))
    assert targets == [{"bbox": [120, 340, 100, 100], "label": "SH-003", "confidence": 0.55}]


def test_locate_targets_bboxes_inside_image_for_edge_touching_objects():
    img = canvas()
    cv2.rectangle(img, (0, 320), (110, 470), (70,) * 3, -1)
    cv2.rectangle(img, (690, 320), (W, 470), (70,) * 3, -1)
    targets = dt.locate_targets(img, "鞋包配件", FakeRule("SH-003", ["鞋包配件"]))
    assert all(_in_bounds(t["bbox"]) for t in targets)
    for t in targets:
        assert t["bbox"][2] >= 4 and t["bbox"][3] >= 4


def test_locate_targets_handles_bad_inputs():
    assert dt.locate_targets(None, "鞋包配件", FakeRule("SH-003", ["鞋包配件"])) == []
    assert dt.locate_targets(np.zeros((0, 0, 3), np.uint8), "鞋包配件", FakeRule("SH-003", [])) == []
    # 规则对象缺字段也不能抛错
    assert dt.locate_targets(canvas(), "挂装正面", object()) == []


def test_locate_targets_accepts_gray_image():
    gray = cv2.cvtColor(shelf([160, 300, 440, 580]), cv2.COLOR_BGR2GRAY)
    targets = dt.locate_targets(gray, "鞋包配件", FakeRule("SH-003", ["鞋包配件"]))
    assert len(targets) >= 3
    assert all(_in_bounds(t["bbox"]) for t in targets)


def test_locate_targets_uses_camera_region_before_full_frame():
    """目标在机位默认区域之外时，允许退回整幅画面（不能因此报"无法定位"）。"""
    img = canvas()
    cv2.rectangle(img, (60, 40), (170, 170), (70,) * 3, -1)     # 位于 r0（画面上部）
    cv2.rectangle(img, (300, 40), (410, 170), (70,) * 3, -1)
    cv2.rectangle(img, (540, 40), (650, 170), (70,) * 3, -1)
    targets = dt.locate_targets(img, "鞋包配件", FakeRule("SH-003", ["鞋包配件"]))
    assert len(targets) >= 3
    assert all(_in_bounds(t["bbox"]) for t in targets)
