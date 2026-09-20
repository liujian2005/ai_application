"""判定引擎测试：契约不变量、T1/T2/T3 三分类、高危项人工确认、证据充分度口径。"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

import agent.engine as engine_mod
from agent.config import DEFAULT_COMPLIANCE_MIN_SUFFICIENCY, Settings, find_cjk_font, get_settings
from agent.contract import (
    Action,
    ReasonType,
    Report,
    Result,
    Severity,
    Status,
    check_invariants,
    deadline_for,
)
from agent.engine import PhotoCtx, _result_of, analyze_photo, inspect, usable_region
from agent.quality_gate import analyze_photo as qg_analyze
from agent.rules import load_rules
from agent.vlm import VLMResult

PROJECT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ruleset():
    return load_rules()


@pytest.fixture()
def cfg(tmp_path):
    settings = Settings(provider="mock", data_dir=tmp_path / "data")
    settings.font_path = find_cjk_font()
    settings.ensure_dirs()
    return settings


class FakeClient:
    """可编排的"真实模型"替身，用于覆盖 VLM 分支（不联网）。"""

    provider = "openai_compat"
    model = "fake-model"

    def __init__(self, responses: dict[str, tuple]):
        self.responses = responses

    def judge(self, img, rule, bbox=None, context=None) -> VLMResult:
        entry = self.responses.get(rule.id, (False, 0.9))
        hit, confidence = entry[0], entry[1]
        if len(entry) > 2:
            issue = entry[2]
        else:
            issue = None if hit is None else ("模型判定命中" if hit else None)
        return VLMResult(hit=hit, confidence=confidence, issue=issue,
                         bbox=bbox, raw={"fake": True})


class CountClient:
    """计数类规则的"真实模型"替身：按调用顺序给出三次裁剪各自的件数（不联网）。

    ``locate_targets`` 也会调用 judge（context.purpose=locate_targets），不计入件数样本。
    """

    provider = "openai_compat"
    model = "fake-count"

    def __init__(self, counts: list[int | None], confidence: float = 0.9,
                 issue: str | None = None):
        self.counts = list(counts)
        self.confidence = confidence
        self.issue = issue
        self.count_calls: list[dict] = []

    def judge(self, img, rule, bbox=None, context=None) -> VLMResult:
        ctx = dict(context or {})
        if ctx.get("purpose") == "locate_targets":
            return VLMResult(hit=None, confidence=0.0, raw={"fake": True, "locate": True})
        index = len(self.count_calls)
        self.count_calls.append({"rule_id": rule.id, "bbox": bbox, "pad": ctx.get("count_pad")})
        count = self.counts[index] if index < len(self.counts) else self.counts[-1]
        return VLMResult(hit=None, confidence=self.confidence, issue=self.issue,
                         bbox=bbox, count=count, raw={"fake": True})


def sharp(h: int = 800, w: int = 1200) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def dark(h: int = 800, w: int = 1200) -> np.ndarray:
    return np.full((h, w, 3), 8, dtype=np.uint8)


def photo(image: np.ndarray, camera: str, pid: str = "p1") -> dict:
    return {"id": pid, "filename": f"{pid}.jpg", "camera": camera, "image": image}


def run(photos, cfg, ruleset, client=None, store_id="T-001"):
    meta = {"store_id": store_id, "store_name": "测试店",
            "submitted_at": datetime.now().isoformat(timespec="seconds")}
    return inspect(photos, meta, cfg, ruleset, client=client)


# ───────────────────────── T2 恒不可判 ─────────────────────────

def test_human_only_rules_never_produce_findings(cfg, ruleset):
    report = run([photo(sharp(), "橱窗模特")], cfg, ruleset, FakeClient({}))
    for rule_id in ("MD-004", "CS-005"):
        entries = [c for c in report.cannot_judge if c.rule_id == rule_id]
        assert len(entries) == 1, f"{rule_id} 应恰好一条无法判断"
        assert entries[0].reason_type == ReasonType.T2
        assert entries[0].action == Action.HUMAN
        assert not [f for f in report.findings + report.suspects if f.rule_id == rule_id]


def test_missing_camera_leads_to_retake(cfg, ruleset):
    report = run([photo(sharp(), "全景")], cfg, ruleset, FakeClient({}))
    entry = [c for c in report.cannot_judge if c.rule_id == "SH-002"]
    assert entry and entry[0].reason_type == ReasonType.T1
    assert entry[0].action == Action.RETAKE
    assert "机位" in entry[0].reason


# ───────────────────────── 高危与三分类 ─────────────────────────

def test_high_severity_requires_human(cfg, ruleset):
    client = FakeClient({"CS-003": (True, 0.95)})
    report = run([photo(sharp(), "通道与消防")], cfg, ruleset, client)
    hit = [f for f in report.findings if f.rule_id == "CS-003"]
    assert hit, "CS-003 应产出 finding"
    assert hit[0].severity == Severity.HIGH
    assert hit[0].requires_human is True
    assert hit[0].bbox and hit[0].evidence_url


def test_low_confidence_becomes_suspect(cfg, ruleset):
    client = FakeClient({"HG-001": (True, 0.30)})
    report = run([photo(sharp(), "挂装近景")], cfg, ruleset, client)
    suspects = [s for s in report.suspects if s.rule_id == "HG-001"]
    assert suspects, "低于阈值应进 suspects"
    assert suspects[0].status == Status.SUSPECT
    assert suspects[0].requires_human is True
    assert not [f for f in report.findings if f.rule_id == "HG-001"]


def test_pt003_unreadable_is_cannot_judge(cfg, ruleset):
    client = FakeClient({"PT-003": (True, 0.9)})
    report = run([photo(sharp(), "价签近景")], cfg, ruleset, client)
    entry = [c for c in report.cannot_judge if c.rule_id == "PT-003"]
    assert entry, "价签读不清必须进无法判断"
    assert "内容无法判断" in entry[0].reason
    assert entry[0].action == Action.RETAKE
    assert not [f for f in report.findings if f.rule_id == "PT-003"]


def test_mock_provider_marks_demo_and_excludes_from_sufficiency(cfg, ruleset):
    report = run([photo(sharp(), "全景")], cfg, ruleset)
    assert report.provider == "mock"
    assert report.disclaimer
    mock_limited = [c for c in report.cannot_judge if "演示模式" in c.reason]
    assert mock_limited, "mock 下应有条目显式说明占位模型不具备能力"
    assert 0.0 <= report.evidence_sufficiency <= 1.0


def test_insufficient_evidence_yields_unknown(cfg, ruleset):
    # 极暗照片：CV 判据也不可用；同时用"真实 provider"避免被 provider_limited 排除
    client = FakeClient({})  # 所有规则返回 clear
    report = run([photo(dark(), "全景")], cfg, ruleset, client)
    assert report.evidence_sufficiency < 0.4
    assert report.result == Result.UNKNOWN


# ───────────────────────── 契约不变量 ─────────────────────────

def test_three_way_partition_and_accounting(cfg, ruleset):
    client = FakeClient({"HG-001": (True, 0.95), "CS-001": (True, 0.4), "MD-001": (None, 0.0)})
    report = run([photo(sharp(), "全景"), photo(sharp(), "挂装近景", "p2")], cfg, ruleset, client)
    ids = ([f.rule_id for f in report.findings] + [s.rule_id for s in report.suspects]
           + [c.rule_id for c in report.cannot_judge])
    assert len(ids) == len(set(ids)), "三类结果不得重复同一规则"
    assert set(ids) <= ruleset.ids()
    assert len(ids) <= len(ruleset.check_rules)
    for finding in report.findings + report.suspects:
        assert finding.bbox and finding.evidence_url
        assert finding.severity.value in {"高", "中", "低"}
        if finding.severity == Severity.HIGH:
            assert finding.requires_human


def test_deadline_matches_severity():
    now = datetime(2026, 9, 19, 10, 0, 0)
    assert deadline_for(Severity.HIGH, now) == (now + timedelta(days=1)).strftime("%Y-%m-%d")
    assert deadline_for(Severity.MEDIUM, now) == (now + timedelta(days=3)).strftime("%Y-%m-%d")
    assert deadline_for(Severity.LOW, now) == (now + timedelta(days=7)).strftime("%Y-%m-%d")


# ───────────────────────── 目标级质量（可用连通块）─────────────────────────

def test_usable_region_prefers_contiguous_clear_area():
    image = dark()
    image[:, :600] = sharp(800, 600)          # 左半清晰，右半全黑
    quality = qg_analyze(image, "全景")
    ctx = PhotoCtx(id="p1", filename="p1.jpg", image=image, camera="全景", quality=quality)
    info = usable_region(ctx, "全景", "ok")
    assert info is not None, "左半清晰区域应可用"
    x, _, w, _ = info["bbox"]
    assert x + w <= 660, f"可用区域不应覆盖右侧全黑区域：{info['bbox']}"
    assert info["status"] == "ok"


def test_all_dark_image_has_no_usable_region():
    image = dark()
    quality = qg_analyze(image, "全景")
    ctx = PhotoCtx(id="p1", filename="p1.jpg", image=image, camera="全景", quality=quality)
    assert usable_region(ctx, "全景", "ok") is None


# ───────────────────────── 计数类规则（模型只报观察量）─────────────────────────

def count_report(cfg, ruleset, counts, confidence=0.9, issue=None, camera="叠装中岛"):
    """跑一条计数类规则（DP-001），返回报告与该批次的模型替身。"""
    client = CountClient(counts, confidence=confidence, issue=issue)
    report = run([photo(sharp(), camera)], cfg, ruleset, client)
    return report, client


def dp001(report):
    return [f for f in report.findings if f.rule_id == "DP-001"], \
        [s for s in report.suspects if s.rule_id == "DP-001"], \
        [c for c in report.cannot_judge if c.rule_id == "DP-001"]


def test_count_over_limit_is_finding_with_engine_generated_issue(cfg, ruleset):
    report, client = count_report(cfg, ruleset, [8, 8, 8],
                                 issue="中间层左侧深色牛仔裤堆叠共 8 件，超出最多 6 件")
    findings, suspects, cannot = dp001(report)
    assert findings and not suspects and not cannot
    finding = findings[0]
    assert finding.severity == Severity.MEDIUM
    assert "本堆可见 8 件" in finding.issue and "超过上限 6 件" in finding.issue
    assert "模型原话" in finding.issue and "深色牛仔裤" in finding.issue
    assert finding.bbox and finding.evidence_url
    assert finding.confidence <= 0.6, "计数类置信度必须封顶 0.6（B3）"


def test_count_uses_three_paddings(cfg, ruleset):
    _, client = count_report(cfg, ruleset, [4, 8, 5])
    pads = [call["pad"] for call in client.count_calls if call["rule_id"] == "DP-001"]
    assert pads == [0, 60, 120], "计数类必须用 3 个不同 padding 各问一次（B2）"


def test_count_within_limit_is_clear(cfg, ruleset):
    report, _ = count_report(cfg, ruleset, [5, 5, 5])
    findings, suspects, cannot = dp001(report)
    assert not findings and not suspects and not cannot


def test_count_threshold_follows_brand_params(cfg, ruleset):
    """阈值取自 rule.threshold，且品牌参数覆盖必须生效（stack_max_items）。"""
    from agent.rules import apply_overrides

    default_findings, _, _ = dp001(count_report(cfg, ruleset, [8, 8, 8])[0])
    assert default_findings, "默认上限 6 件：8 件应判不合规"

    relaxed = apply_overrides(ruleset, {"stack_max_items": 10})
    findings, suspects, cannot = dp001(count_report(cfg, relaxed, [8, 8, 8])[0])
    assert not findings and not suspects and not cannot, "品牌上限改为 10 件后 8 件应在范围内"


def test_count_unstable_samples_become_suspect(cfg, ruleset):
    report, _ = count_report(cfg, ruleset, [4, 8, 5])
    findings, suspects, cannot = dp001(report)
    assert suspects and not findings and not cannot, "极差 > 1 时不得给确定结论"
    assert suspects[0].status == Status.SUSPECT
    assert suspects[0].requires_human is True
    assert "不稳定" in suspects[0].issue and "4/8/5" in suspects[0].issue


def test_count_all_samples_missing_is_cannot_judge(cfg, ruleset):
    report, _ = count_report(cfg, ruleset, [None, None, None], issue="被叠压遮挡，数不清")
    findings, suspects, cannot = dp001(report)
    assert cannot and not findings and not suspects, "三样本全 None 必须走无法判断，不得猜数字"
    assert cannot[0].reason_type == ReasonType.T1 and cannot[0].action == Action.RETAKE
    assert "计数结果不可用" in cannot[0].reason and "被叠压遮挡" in cannot[0].reason


def test_count_rule_under_mock_is_provider_limited(cfg, ruleset):
    """mock 下计数类仍是"占位模型不具备能力"，不得被当成照片证据不足（保持原口径）。"""
    report = run([photo(sharp(), "叠装中岛")], cfg, ruleset)
    entry = [c for c in report.cannot_judge if c.rule_id == "DP-001"]
    assert entry and "演示模式" in entry[0].reason
    assert entry[0].reason_type == ReasonType.T2


# ───────────────────────── 遮挡语义（A1）─────────────────────────

def test_occlusion_issue_is_downgraded_to_cannot_judge(cfg, ruleset):
    client = FakeClient({"HG-001": (True, 0.95, "挂钩被衣物遮挡，看不清方向是否一致")})
    report = run([photo(sharp(), "挂装近景")], cfg, ruleset, client)
    assert not [f for f in report.findings if f.rule_id == "HG-001"]
    assert not [s for s in report.suspects if s.rule_id == "HG-001"]
    entry = [c for c in report.cannot_judge if c.rule_id == "HG-001"]
    assert entry, "遮挡语义必须降级为无法判断"
    assert entry[0].reason_type == ReasonType.T1 and entry[0].action == Action.RETAKE
    assert "疑似被遮挡，无法确认，请补拍" in entry[0].reason


def test_clear_issue_without_occlusion_still_finds(cfg, ruleset):
    client = FakeClient({"HG-001": (True, 0.95, "同组衣架方向不一致，3 个挂钩开口朝外")})
    report = run([photo(sharp(), "挂装近景")], cfg, ruleset, client)
    assert [f for f in report.findings if f.rule_id == "HG-001"]


# ───────────────────────── 整店级"材料不全"门控（A6）─────────────────────────

def test_missing_required_camera_forces_unknown_and_keeps_findings(cfg, ruleset):
    client = FakeClient({"HG-001": (True, 0.95, "同组衣架方向不一致")})
    report = run([photo(sharp(), "挂装近景")], cfg, ruleset, client)
    assert report.result == Result.UNKNOWN
    assert report.result_reason.startswith("材料不全：缺少【")
    assert "机位照片" in report.result_reason
    for camera in ("橱窗模特", "叠装中岛", "鞋包配件", "通道与消防"):
        assert camera in report.result_reason
    assert [f for f in report.findings if f.rule_id == "HG-001"], "材料不全不得丢掉已发现的问题"


def test_full_required_cameras_are_not_blocked_by_materials_gate(cfg, ruleset):
    photos = [photo(sharp(480, 640), camera, f"p{i}")
              for i, camera in enumerate(ruleset.required_cameras)]
    report = run(photos, cfg, ruleset, FakeClient({}))
    assert "材料不全" not in report.result_reason


# ───────────────────── 结果优先级：安全优先（真实链路验证.md §9）─────────────────────

ALL_CAMERAS = ["橱窗模特", "挂装正面", "挂装近景", "侧挂区", "叠装中岛",
               "鞋包配件", "价签近景", "通道与消防", "全景"]


def shelf_scene(h: int = 800, w: int = 1200) -> np.ndarray:
    """合成"货架场景"：既有纹理（能过质量门控）又有等距竖条/水平杆/对齐层板（CV 判据不误报）。"""
    import cv2

    rng = np.random.default_rng(3)
    img = np.clip(np.full((h, w, 3), 205, np.int16) + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)
    for x in range(100, 100 + 14 * 70, 70):          # 等距竖条 → HG-003/HG-004
        cv2.rectangle(img, (x - 7, 100), (x + 7, 700), (60,) * 3, -1)
    for y in (40, 760):                              # 水平杆 → CS-004
        cv2.rectangle(img, (0, y - 2), (w, y + 2), (60,) * 3, -1)
    for i in range(5):                               # 对齐层板 → DP-002
        cv2.rectangle(img, (400, 120 + i * 60), (700, 150 + i * 60), (80,) * 3, -1)
    return img


def test_high_severity_finding_beats_incomplete_materials_and_low_sufficiency(cfg, ruleset):
    """① 高严重度 finding 优先：缺必需机位 + 充分度很低，也必须判"不合规"。

    run() 直接调 inspect()，不抛 ContractViolation 即通过——旧不变量
    "证据充分度 <0.4 ⇒ 必须无法判断"会在这里误报（本用例的存在理由）。
    """
    client = FakeClient({"CS-003": (True, 0.95, "通道被纸箱占用，疏散走道受阻")})
    report = run([photo(sharp(), "通道与消防")], cfg, ruleset, client)
    hit = [f for f in report.findings if f.rule_id == "CS-003"]
    assert hit and hit[0].severity == Severity.HIGH
    assert report.evidence_sufficiency < 0.4, "本用例要求充分度低于旧不变量阈值"
    assert "材料不全" not in report.result_reason
    assert report.result == Result.FAIL


def test_medium_severity_finding_beats_incomplete_materials(cfg, ruleset):
    """② 中严重度 finding 同样无视材料完整性。"""
    client = FakeClient({"CS-001": (True, 0.95, "地面有纸屑与污渍")})
    report = run([photo(sharp(), "通道与消防")], cfg, ruleset, client)
    assert [f for f in report.findings if f.rule_id == "CS-001"]
    assert any("缺少【" in c.reason for c in report.cannot_judge), "本批次确实材料不全"
    assert "材料不全" not in report.result_reason
    assert report.result == Result.FAIL


def test_low_severity_finding_with_incomplete_materials_is_unknown(cfg, ruleset):
    """③ 只有低严重度 finding + 材料不全 → 无法判断，但 reason 必须点名已发现的问题。"""
    client = FakeClient({"HG-001": (True, 0.95, "同组衣架方向不一致")})
    report = run([photo(sharp(), "挂装近景")], cfg, ruleset, client)
    assert [f for f in report.findings if f.rule_id == "HG-001"]
    assert all(f.severity == Severity.LOW for f in report.findings)
    assert report.result == Result.UNKNOWN
    assert report.result_reason.startswith("材料不全：缺少【")
    assert "低严重度" in report.result_reason and "详见问题清单" in report.result_reason


def test_no_findings_with_complete_materials_and_high_sufficiency_is_pass(cfg, ruleset):
    """④ 材料完整 + 充分度达标 + 无 finding → 合规（9 个机位齐全，模型每条都答"无问题"）。"""
    photos = [photo(shelf_scene(), camera, f"p{i}") for i, camera in enumerate(ALL_CAMERAS)]
    report = run(photos, cfg, ruleset, FakeClient({}))
    assert report.findings == []
    assert report.evidence_sufficiency >= cfg.compliance_min_sufficiency
    assert "材料不全" not in report.result_reason
    assert report.result == Result.PASS


def test_no_findings_with_insufficient_evidence_is_unknown(cfg, ruleset):
    """⑤ 无 finding 但充分度不足 → 无法判断（合规必须建立在"确实看到了"之上）。"""
    result, reason = _result_of([], 0.55)
    assert result == Result.UNKNOWN and "证据不足" in reason
    report = run([photo(dark(), "全景")], cfg, ruleset, FakeClient({}))
    assert report.findings == []
    assert report.evidence_sufficiency < cfg.compliance_min_sufficiency
    assert report.result == Result.UNKNOWN


def test_invariant_fail_result_requires_at_least_one_finding():
    """⑥ "不合规"必须至少有一条 finding（替代被删除的"充分度 <0.4 ⇒ 无法判断"）。"""
    report = Report(inspection_id="insp_test", store_id="S-1",
                    submitted_at="2026-09-20T10:00:00", provider="openai_compat",
                    rules_version="1.1.0", result=Result.FAIL, result_reason="凭空判定的不合规")
    problems = check_invariants(report)
    assert any("不合规" in p and "finding" in p for p in problems), problems


# ───────────────────────── 合规门槛（A3：0.4 → 0.70）─────────────────────────

def test_compliance_threshold_maps_sufficiency_to_result():
    assert Settings().compliance_min_sufficiency == 0.70
    result, reason = _result_of([], 0.65)
    assert result == Result.UNKNOWN and "65%" in reason
    result, reason = _result_of([], 0.75)
    assert result == Result.PASS and "75%" in reason


def test_compliance_threshold_comes_from_settings(cfg, ruleset, monkeypatch):
    seen: dict = {}
    real = engine_mod._result_of

    def spy(findings, sufficiency, min_sufficiency=DEFAULT_COMPLIANCE_MIN_SUFFICIENCY):
        seen["min_sufficiency"] = min_sufficiency
        return real(findings, sufficiency, min_sufficiency)

    monkeypatch.setattr(engine_mod, "_result_of", spy)
    cfg.compliance_min_sufficiency = 0.66
    run([photo(sharp(480, 640), "全景")], cfg, ruleset, FakeClient({}))
    assert seen["min_sufficiency"] == 0.66, "整店结论必须用 Settings 的门槛，而不是写死的 0.4"


def test_compliance_threshold_is_configurable_by_env(monkeypatch):
    monkeypatch.setenv("COMPLIANCE_MIN_SUFFICIENCY", "0.55")
    assert get_settings().compliance_min_sufficiency == 0.55


# ───────────────────────── 价签类只在近景机位判（A2）─────────────────────────

def test_price_tag_on_wide_camera_needs_closeup(cfg, ruleset):
    client = FakeClient({"PT-001": (True, 0.95)})
    report = run([photo(sharp(), "挂装正面")], cfg, ruleset, client)
    assert not [f for f in report.findings if f.rule_id == "PT-001"]
    entry = [c for c in report.cannot_judge if c.rule_id == "PT-001"]
    assert entry, "广角机位下价签类必须走 T1 缺机位"
    assert entry[0].reason_type == ReasonType.T1 and entry[0].action == Action.RETAKE
    assert "价签近景" in entry[0].reason


# ───────────────────────── 真实素材（存在才跑）─────────────────────────

@pytest.mark.skipif(not (PROJECT / ".research" / "store1.jpg").exists(),
                    reason="缺少真实素材 .research/store1.jpg")
def test_real_photo_end_to_end_mock(cfg, ruleset):
    import cv2

    image = cv2.imread(str(PROJECT / ".research" / "store1.jpg"))
    report = run([photo(image, "挂装正面")], cfg, ruleset)
    assert report.result in set(Result)
    assert report.summary.total_rules == len(ruleset.check_rules)
    assert report.photos[0].quality.tiles, "应有 24 块质量分块"
    assert report.photos[0].quality.annotated_url
    assert len(report.photos[0].quality.tiles) == 24
