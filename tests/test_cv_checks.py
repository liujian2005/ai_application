"""cv_checks 合成图单测：等距/0°/对齐等可判别场景的确定性断言。

判据口径见 docs/prd/10-features/F02/F03/F05；阈值默认值须与 agent/rules.yaml 一致。
"""
from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import cv_checks as cv  # noqa: E402

RNG = np.random.default_rng(20260919)
W, H = 800, 600
DARK = 70
BAR_DARK = 60
BG = 205


# ────────────────────────────── 合成图工具 ──────────────────────────────
def canvas(w: int = W, h: int = H, bg: int = BG, noise: float = 4.0) -> np.ndarray:
    img = np.full((h, w, 3), bg, np.uint8)
    if noise:
        img = np.clip(img.astype(np.int16) + RNG.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def vertical_bars(centers, bar: int = 14, y0: int = 60, y1: int = 540, color: int = DARK) -> np.ndarray:
    img = canvas()
    for c in centers:
        cv2.rectangle(img, (int(c - bar / 2), y0), (int(c + bar / 2), y1), (color,) * 3, -1)
    return img


def hanging_rack(centers, bar: int = 60, rod: bool = True) -> np.ndarray:
    img = canvas()
    if rod:
        cv2.rectangle(img, (0, 78), (W, 86), (BAR_DARK,) * 3, -1)
    for c in centers:
        cv2.rectangle(img, (int(c - bar / 2), 92), (int(c + bar / 2), 520), (90,) * 3, -1)
    return img


def stacked_layers(lefts, width: int = 300, layer_h: int = 30, step: int = 80) -> np.ndarray:
    img = canvas()
    for i, left in enumerate(lefts):
        y = 100 + i * step
        cv2.rectangle(img, (left, y), (left + width, y + layer_h), (80,) * 3, -1)
    return img


def assert_contract(result: dict):
    assert set(["verdict", "confidence", "metrics"]).issubset(result.keys())
    assert isinstance(result["verdict"], str) and result["verdict"]
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["metrics"], dict)


# ────────────────────────────── 1. 间距均匀性 ──────────────────────────────
def test_spacing_evenness_uniform_bars():
    img = vertical_bars([100 + i * 70 for i in range(9)])
    r = cv.spacing_evenness(img, [0, 0, W, H])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_EVEN
    assert r["metrics"]["cv"] < 0.05
    assert r["metrics"]["n_gaps"] >= 4
    assert r["metrics"]["insufficient_samples"] is False


def test_spacing_evenness_uneven_bars():
    img = vertical_bars([100, 150, 320, 370, 610, 660])
    r = cv.spacing_evenness(img, [0, 0, W, H])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_UNEVEN
    assert r["metrics"]["cv"] > 0.35


def test_spacing_evenness_tight_pitch_still_uniform():
    """衣物紧贴（间距小于衣宽）时也要判"均匀"，不能被边缘对结构骗成不均匀。"""
    img = vertical_bars([100 + i * 40 for i in range(12)])
    assert cv.spacing_evenness(img, [0, 0, W, H])["verdict"] == cv.VERDICT_EVEN


def test_spacing_evenness_single_edge_lines_uniform():
    """每条边界只有一根竖线时不能错误配成"衣物中心"，等距线序仍判均匀。"""
    img = canvas()
    for x in (100, 170, 240, 310, 380, 450):
        cv2.rectangle(img, (x, 60), (x + 3, 540), (BAR_DARK,) * 3, -1)
    r = cv.spacing_evenness(img, [0, 0, W, H])
    assert r["verdict"] == cv.VERDICT_EVEN
    assert r["metrics"]["mode"] == "edge_positions"


def test_spacing_evenness_too_few_samples_low_confidence():
    """样本 < 4 → 置信度 < 0.3 且标记 insufficient_samples（引擎应转疑似）。"""
    img = vertical_bars([300, 400])
    r = cv.spacing_evenness(img, [0, 0, W, H])
    assert_contract(r)
    assert r["metrics"]["n_gaps"] < 4
    assert r["metrics"]["insufficient_samples"] is True
    assert r["confidence"] < 0.3
    assert r["metrics"]["route_hint"] == "suspect"


def test_spacing_evenness_blank_region_is_unknown():
    r = cv.spacing_evenness(canvas(), [0, 0, W, H])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["confidence"] == 0.0
    assert r["metrics"]["route_hint"] == "retake"


def test_spacing_evenness_invalid_bbox_is_unknown():
    r = cv.spacing_evenness(canvas(), [900, 900, 50, 50])
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["confidence"] == 0.0


# ────────────────────────────── 2. 垂直度 ──────────────────────────────
def test_verticality_vertical_line():
    img = canvas()
    cv2.rectangle(img, (390, 80), (430, 520), (BAR_DARK,) * 3, -1)
    r = cv.verticality(img, [0, 0, W, H])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_VERTICAL
    assert r["metrics"]["max_abs_dev_deg"] < 2.0


def test_verticality_15_degree_tilt():
    img = canvas()
    dx = int(440 * np.tan(np.radians(15)))
    cv2.line(img, (300, 80), (300 + dx, 520), (BAR_DARK,) * 3, 26)
    r = cv.verticality(img, [0, 0, W, H])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_NOT_VERTICAL
    assert r["metrics"]["outlier_ratio"] > 0.25
    assert 13.0 < abs(r["metrics"]["median_dev_deg"]) < 17.0


def test_verticality_blank_region_is_unknown():
    r = cv.verticality(canvas(), [0, 0, W, H])
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["confidence"] == 0.0


def test_verticality_accepts_custom_thresholds():
    img = canvas()
    cv2.line(img, (300, 80), (300 + int(440 * np.tan(np.radians(6))), 520), (BAR_DARK,) * 3, 26)
    assert cv.verticality(img, [0, 0, W, H])["verdict"] == cv.VERDICT_VERTICAL
    strict = cv.verticality(img, [0, 0, W, H], {"max_angle_deg": 5.0})
    assert strict["verdict"] == cv.VERDICT_NOT_VERTICAL


# ────────────────────────────── 3. 倾斜 ──────────────────────────────
def test_tilt_angles_level_line():
    img = canvas()
    cv2.line(img, (120, 300), (680, 300), (BAR_DARK,) * 3, 5)
    r = cv.tilt_angles(img)
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_LEVEL
    assert abs(r["metrics"]["median_deg"]) <= 2.0


def test_tilt_angles_three_degree_tilt():
    img = canvas()
    cv2.line(img, (120, 300), (680, 300 + int(560 * np.tan(np.radians(3)))), (BAR_DARK,) * 3, 5)
    r = cv.tilt_angles(img)
    assert r["verdict"] == cv.VERDICT_TILTED
    assert r["metrics"]["max_dev_deg"] > 2.0
    assert "median_deg" in r["metrics"] and "max_dev_deg" in r["metrics"]


def test_tilt_angles_no_long_line_is_unknown():
    """空白图没有可用长直线 → 无法判断 + confidence=0（正确行为，不是失败）。"""
    r = cv.tilt_angles(canvas())
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["confidence"] == 0.0
    assert r["metrics"]["n_lines"] == 0
    assert r["metrics"]["median_deg"] is None and r["metrics"]["max_dev_deg"] is None


def test_tilt_angles_short_line_below_min_len_is_unknown():
    img = canvas()
    cv2.line(img, (100, 300), (250, 300), (BAR_DARK,) * 3, 5)   # 远短于 0.25×800
    assert cv.tilt_angles(img)["verdict"] == cv.VERDICT_UNKNOWN


# ────────────────────────────── 4. 前沿对齐 ──────────────────────────────
def test_edge_alignment_aligned_stack():
    r = cv.edge_alignment(stacked_layers([250] * 5), [50, 60, 700, 520])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_ALIGNED
    assert r["metrics"]["n_edges"] >= 3
    assert r["metrics"]["residual_ratio"] <= 0.06


def test_edge_alignment_misaligned_stack():
    r = cv.edge_alignment(stacked_layers([250, 330, 170, 350, 230]), [50, 60, 700, 520])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_MISALIGNED
    assert r["metrics"]["residual_ratio"] > 0.06


def test_edge_alignment_respects_param_override():
    img = stacked_layers([250, 330, 170, 350, 230])
    assert cv.edge_alignment(img, [50, 60, 700, 520], {"residual_max": 0.5})["verdict"] == cv.VERDICT_ALIGNED


def test_edge_alignment_blank_is_unknown():
    r = cv.edge_alignment(canvas(), [0, 0, W, H])
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["confidence"] == 0.0


# ────────────────────────────── 5. 空挂比例 ──────────────────────────────
def test_hanging_occupancy_full_rack():
    img = hanging_rack([45 + i * 85 for i in range(9)], bar=74)
    r = cv.hanging_occupancy(img, [0, 0, W, H])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_NORMAL
    assert r["metrics"]["empty_ratio"] <= 0.30


def test_hanging_occupancy_half_empty_rack():
    img = hanging_rack([45 + i * 85 for i in range(4)])
    r = cv.hanging_occupancy(img, [0, 0, W, H])
    assert r["verdict"] == cv.VERDICT_TOO_EMPTY
    assert r["metrics"]["empty_ratio"] > 0.30


def test_hanging_occupancy_empty_rack():
    r = cv.hanging_occupancy(hanging_rack([]), [0, 0, W, H])
    assert r["verdict"] == cv.VERDICT_TOO_EMPTY
    assert r["metrics"]["empty_ratio"] > 0.9


def test_hanging_occupancy_short_rod_is_unknown():
    """挂杆可见长度 < min_rod_px → 占用比例不可判（不许猜）。"""
    r = cv.hanging_occupancy(hanging_rack([40, 120], bar=60), [0, 0, 150, H])
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["confidence"] == 0.0
    assert r["metrics"]["rod_px"] < r["metrics"]["min_rod_px"]


# ────────────────────────────── 6. 中心点等距 ──────────────────────────────
def test_even_spacing_of_points_uniform():
    r = cv.even_spacing_of_points([(100 + i * 100, 300) for i in range(6)])
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_EVEN
    assert r["metrics"]["cv"] < 0.05


def test_even_spacing_of_points_uneven():
    r = cv.even_spacing_of_points([(100, 300), (140, 300), (320, 300), (380, 300), (560, 300)])
    assert r["verdict"] == cv.VERDICT_UNEVEN
    assert r["metrics"]["cv"] > 0.30


def test_even_spacing_of_points_few_points_low_confidence():
    r = cv.even_spacing_of_points([(100, 300), (140, 300)])
    assert r["metrics"]["insufficient_samples"] is True
    assert r["confidence"] < 0.3
    assert r["metrics"]["route_hint"] == "suspect"
    assert cv.even_spacing_of_points([])["verdict"] == cv.VERDICT_UNKNOWN


def test_even_spacing_of_points_cv_max_from_params():
    pts = [(0, 300), (100, 300), (230, 300), (330, 300), (460, 300)]
    assert cv.even_spacing_of_points(pts)["verdict"] == cv.VERDICT_EVEN          # 默认 0.30
    strict = cv.even_spacing_of_points(pts, {"cv_max": 0.05})
    assert strict["verdict"] == cv.VERDICT_UNEVEN


def test_even_spacing_of_points_vertical_row():
    """竖排目标按 y 轴排序（axis 自适应）。"""
    r = cv.even_spacing_of_points([(300, 100 + i * 90) for i in range(6)])
    assert r["metrics"]["axis"] == "y"
    assert r["verdict"] == cv.VERDICT_EVEN


# ────────────────────────────── 7. 色序 ──────────────────────────────
def _color_boxes(levels):
    img = canvas()
    boxes = []
    for i, level in enumerate(levels):
        x = 20 + i * 100
        cv2.rectangle(img, (x, 200), (x + 60, 260), (level,) * 3, -1)
        boxes.append([x, 200, 60, 60])
    return img, boxes


def test_color_sequence_without_brand_params_is_unknown():
    """无品牌色阶参数 → 必须"无法判断"（不许猜）。"""
    img, boxes = _color_boxes([230, 180, 130, 80, 40])
    r = cv.color_sequence(img, boxes)
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["confidence"] == 0.0
    assert r["metrics"]["route_hint"] == "cannot_judge"
    assert cv.color_sequence(img, boxes, {"color_sequence": "  "})["verdict"] == cv.VERDICT_UNKNOWN


def test_color_sequence_light_to_dark_ok():
    img, boxes = _color_boxes([230, 180, 130, 80, 40])
    r = cv.color_sequence(img, boxes, {"color_sequence": "由浅至深"})
    assert r["verdict"] == cv.VERDICT_COLOR_OK
    assert r["metrics"]["spearman"] < -0.8


def test_color_sequence_light_to_dark_reversed_is_violation():
    img, boxes = _color_boxes([40, 80, 130, 180, 230])
    r = cv.color_sequence(img, boxes, {"color_sequence": "由浅至深"})
    assert r["verdict"] == cv.VERDICT_COLOR_BAD


def test_color_sequence_unknown_direction_is_unknown():
    img, boxes = _color_boxes([230, 180, 130, 80, 40])
    r = cv.color_sequence(img, boxes, {"color_sequence": "按心情排列"})
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["metrics"]["route_hint"] == "cannot_judge"


def test_color_sequence_too_few_boxes():
    img, boxes = _color_boxes([230, 180])
    r = cv.color_sequence(img, boxes[:1], {"color_sequence": "由浅至深"})
    assert r["verdict"] == cv.VERDICT_UNKNOWN
    assert r["metrics"]["insufficient_samples"] is True


# ────────────────────────────── 8. 默认值与契约一致性 ──────────────────────────────
def test_defaults_mirror_rules_yaml_brand_params():
    rules = yaml.safe_load((ROOT / "agent" / "rules.yaml").read_text(encoding="utf-8"))
    brand = rules["meta"]["brand_params"]
    assert cv.DEFAULTS["spacing_cv_max"] == pytest.approx(brand["spacing_cv_max"])
    assert cv.DEFAULTS["shoes_spacing_cv_max"] == pytest.approx(brand["shoes_spacing_cv_max"])
    assert cv.DEFAULTS["empty_hang_ratio_max"] == pytest.approx(brand["empty_hang_ratio_max"])
    assert cv.DEFAULTS["tilt_deg_max"] == pytest.approx(brand["tilt_deg_max"])
    assert cv.DEFAULTS["alignment_residual_max"] == pytest.approx(brand["alignment_residual_max"])
    assert brand["color_sequence"] == "由浅至深"
    assert cv.DEFAULTS["color_sequence"] is None      # 未传品牌参数时不得给结论


def test_rule_thresholds_are_supported_by_params():
    rules = yaml.safe_load((ROOT / "agent" / "rules.yaml").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rules["rules"]}
    assert by_id["HG-003"]["threshold"]["cv_max"] == pytest.approx(cv.DEFAULTS["spacing_cv_max"])
    assert by_id["HG-003"]["threshold"]["min_samples"] == 4
    assert by_id["HG-006"]["threshold"]["empty_ratio_max"] == pytest.approx(cv.DEFAULTS["empty_hang_ratio_max"])
    assert by_id["DP-002"]["threshold"]["residual_max"] == pytest.approx(cv.DEFAULTS["alignment_residual_max"])
    assert by_id["CS-004"]["threshold"]["max_deg"] == pytest.approx(cv.DEFAULTS["tilt_deg_max"])
    assert by_id["SH-003"]["threshold"]["cv_max"] == pytest.approx(cv.DEFAULTS["shoes_spacing_cv_max"])


def test_every_cv_rule_threshold_dict_is_accepted_as_params():
    """引擎会把 rule.threshold 直接当 params 传进来：每个 cv 规则的口径必须能读进去。"""
    rules = yaml.safe_load((ROOT / "agent" / "rules.yaml").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rules["rules"]}
    brand = rules["meta"]["brand_params"]

    rack = hanging_rack([45 + i * 85 for i in range(9)], bar=74)
    bars = vertical_bars([100 + i * 70 for i in range(9)])
    stack = stacked_layers([250] * 5)
    tilt = canvas()
    cv2.line(tilt, (120, 300), (680, 300), (BAR_DARK,) * 3, 5)

    calls = {
        "HG-003": (cv.spacing_evenness, (bars, [0, 0, W, H]), "cv_max"),
        "HG-004": (cv.verticality, (bars, [0, 0, W, H]), "max_angle_deg"),
        "HG-006": (cv.hanging_occupancy, (rack, [0, 0, W, H]), "empty_ratio_max"),
        "DP-002": (cv.edge_alignment, (stack, [0, 0, W, H]), "residual_max"),
        "CS-004": (cv.tilt_angles, (tilt,), "max_deg"),
        "SH-003": (cv.even_spacing_of_points, ([(100 + i * 100, 300) for i in range(6)],), "cv_max"),
    }
    for rule_id, (func, args, echoed_key) in calls.items():
        threshold = dict(by_id[rule_id]["threshold"])
        r = func(*args, params=threshold)
        assert_contract(r)
        assert r["metrics"][echoed_key] == pytest.approx(threshold[echoed_key])
        assert r["verdict"] != cv.VERDICT_UNKNOWN

    hg005 = by_id["HG-005"]
    colors = [230, 180, 130, 80, 40]
    boxes = [[20 + i * 100, 200, 60, 60] for i in range(5)]
    color_img = canvas()
    for i, level in enumerate(colors):
        x = 20 + i * 100
        cv2.rectangle(color_img, (x, 200), (x + 60, 260), (level,) * 3, -1)
    params = {"color_sequence": brand["color_sequence"], **hg005["threshold"]}
    r = cv.color_sequence(color_img, boxes, params)
    assert_contract(r)
    assert r["verdict"] == cv.VERDICT_COLOR_OK
    assert r["metrics"]["color_sequence"] == brand["color_sequence"]


@pytest.mark.parametrize("func_name,args", [
    ("spacing_evenness", (None, [0, 0, 10, 10])),
    ("verticality", (None, [0, 0, 10, 10])),
    ("edge_alignment", (None, [0, 0, 10, 10])),
    ("hanging_occupancy", (None, [0, 0, 10, 10])),
    ("tilt_angles", (None,)),
    ("even_spacing_of_points", ([],)),
    ("color_sequence", (None, [])),
])
def test_functions_never_raise_and_return_contract(func_name, args):
    out = getattr(cv, func_name)(*args)
    assert_contract(out)
    assert out["verdict"] == cv.VERDICT_UNKNOWN
    assert out["confidence"] == 0.0


def test_gray_input_is_accepted():
    gray = cv2.cvtColor(vertical_bars([100 + i * 70 for i in range(9)]), cv2.COLOR_BGR2GRAY)
    assert cv.spacing_evenness(gray, [0, 0, W, H])["verdict"] == cv.VERDICT_EVEN
