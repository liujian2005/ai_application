"""整改闭环对照测试：状态归一（六值）、过渡分类、机位可比性、整改率口径。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from agent.compare import CATEGORIES, STATES, compare, render_markdown, rule_state
from agent.contract import (
    Action,
    CannotJudge,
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
)
from agent.rules import load_rules

NOW = datetime(2026, 9, 20, 10, 0, 0)
_RULESET = load_rules()
CHECK_RULES = len(_RULESET.check_rules)      # 27：报告的 summary.total_rules 应与之一致
RULES_VERSION = _RULESET.version


def day(offset: int) -> datetime:
    return NOW + timedelta(days=offset)


def photo(camera: str, pid: str = "p1") -> Photo:
    return Photo(id=pid, filename=f"{pid}.jpg", camera=camera, size=[1200, 800],
                 quality=PhotoQuality(status="ok", ok=24, warn=0, fail=0))


def finding(rule_id: str, deadline: str, *, camera: str = "挂装正面", severity: Severity = Severity.LOW,
            title: str = "测试问题", issue: str = "可见间距不均", category: str = "挂装",
            status: Status = Status.CONFIRMED) -> Finding:
    return Finding(id=f"f_{rule_id}", rule_id=rule_id, category=category, title=title, issue=issue,
                   standard="挂装间距均匀（3–6cm）", source="项目要求.md#陈列检查规则",
                   region=f"{camera} · 中部", camera=camera, photo_id="p1", bbox=[10, 10, 100, 100],
                   severity=severity, confidence=0.9, status=status, method=Method.CV_GEOMETRY,
                   evidence_url=f"/media/insp/f_{rule_id}.jpg", remediation="按标准调整",
                   suggested_deadline=deadline)


def cannot(rule_id: str, *, action: Action = Action.RETAKE, camera: str | None = None,
           category: str = "挂装", title: str = "测试项") -> CannotJudge:
    retake = action == Action.RETAKE
    return CannotJudge(rule_id=rule_id, category=category, title=title,
                       reason_type=ReasonType.T1 if retake else ReasonType.T2,
                       reason="照片模糊，无法确认，请补拍" if retake else "需现场触感确认",
                       camera=camera, photo_id=None, action=action)


def report(iid: str, *, store: str = "SH-0123", at: datetime | None = None,
           photos: tuple[Photo, ...] = (), findings: tuple[Finding, ...] = (),
           suspects: tuple[Finding, ...] = (), cannots: tuple[CannotJudge, ...] = (),
           provider: str = "openai_compat", total_rules: int = CHECK_RULES,
           rules_version: str = RULES_VERSION) -> Report:
    at = at or NOW
    return Report(inspection_id=iid, store_id=store, store_name="测试店",
                  submitted_at=at.isoformat(timespec="seconds"), provider=provider,
                  rules_version=rules_version,
                  result=Result.FAIL if findings else Result.UNKNOWN, result_reason="测试用报告",
                  evidence_sufficiency=0.5,
                  summary=Summary(high=sum(1 for f in findings if f.severity == Severity.HIGH),
                                  medium=sum(1 for f in findings if f.severity == Severity.MEDIUM),
                                  low=sum(1 for f in findings if f.severity == Severity.LOW),
                                  suspects=len(suspects), cannot_judge=len(cannots),
                                  total_rules=total_rules),
                  photos=list(photos), findings=list(findings), suspects=list(suspects),
                  cannot_judge=list(cannots))


def bucket(cmp: dict, name: str) -> dict[str, dict]:
    return {item["rule_id"]: item for item in cmp[name]}


def _rate_lines(markdown: str) -> list[str]:
    """只取"闭环计数"块里那两个率的行（口径说明里也有同样词，不能混淆）。"""
    block = markdown.split("**闭环计数**", 1)[1].split("\n## ", 1)[0]
    return [line for line in block.splitlines()
            if line.startswith("- **整改率") or line.startswith("- **补拍后新可判率")]


# ───────────────────────── ① 已整改 ─────────────────────────

def test_finding_to_clear_is_resolved():
    before = report("b1", photos=(photo("挂装正面"),), findings=(finding("HG-003", "2026-09-27"),))
    after = report("a1", photos=(photo("挂装正面"),), at=day(5))
    cmp = compare(before, after)

    assert [i["rule_id"] for i in cmp["resolved"]] == ["HG-003"]
    assert bucket(cmp, "resolved")["HG-003"]["before_state"] == "finding"
    assert bucket(cmp, "resolved")["HG-003"]["after_state"] == "clear"
    assert cmp["counts"]["resolved"] == 1
    assert cmp["closure_metrics"]["resolution_rate"] == 1.0


# ───────────────────────── ② 未整改 + 逾期 ─────────────────────────

def test_finding_to_finding_is_still_open_with_overdue():
    before = report("b1", photos=(photo("挂装正面"), photo("叠装中岛", "p2")),
                    findings=(finding("HG-003", "2026-09-22"),
                              finding("DP-002", "2026-09-30", camera="叠装中岛")),
                    at=NOW)
    after = report("a1", photos=(photo("挂装正面"), photo("叠装中岛", "p2")),
                   findings=(finding("HG-003", "2026-09-26"),
                             finding("DP-002", "2026-10-02", camera="叠装中岛")),
                   at=day(5))  # 2026-09-25

    cmp = compare(before, after)
    items = bucket(cmp, "still_open")
    assert set(items) == {"HG-003", "DP-002"}
    assert items["HG-003"]["overdue"] is True and items["HG-003"]["overdue_days"] == 3
    assert "逾期 3 天" in items["HG-003"]["note"]
    assert items["DP-002"]["overdue"] is False and items["DP-002"]["overdue_days"] == 0
    assert cmp["closure_metrics"]["overdue_count"] == 1
    assert cmp["counts"]["resolution_rate"] == 0.0, "只有未整改项时整改率为 0（不是 null）"
    assert cmp["still_open"][0]["rule_id"] == "HG-003", "逾期项排前面"


def test_deadline_on_the_same_day_is_not_overdue():
    before = report("b1", photos=(photo("挂装正面"),), findings=(finding("HG-003", "2026-09-25"),))
    after = report("a1", photos=(photo("挂装正面"),),
                   findings=(finding("HG-003", "2026-09-28"),), at=day(5))
    item = bucket(compare(before, after), "still_open")["HG-003"]
    assert item["overdue"] is False and item["overdue_days"] == 0


# ───────────────────────── ③ 补拍后新可判 ─────────────────────────

def test_cannot_retake_to_finding_is_newly_judged():
    before = report("b1", photos=(photo("挂装正面"),),
                    cannots=(cannot("HG-001", camera="挂装正面", title="衣架方向一致"),))
    after = report("a1", photos=(photo("挂装正面"),),
                   findings=(finding("HG-001", "2026-09-28",),), at=day(3))
    cmp = compare(before, after)
    item = bucket(cmp, "newly_judged")["HG-001"]
    assert item["before_state"] == "cannot_retake" and item["after_state"] == "finding"
    assert "补拍后终于可判" in item["note"]


def test_retake_closes_camera_gap_and_counts_as_newly_judged():
    """T1 补拍闭环的正例：前一轮缺该机位、复拍补上并判为无问题。"""
    before = report("b1", photos=(photo("全景"),),
                    cannots=(cannot("HG-001", title="衣架方向一致"),))
    after = report("a1", photos=(photo("挂装正面"),), at=day(1))
    cmp = compare(before, after)
    item = bucket(cmp, "newly_judged")["HG-001"]
    assert item["after_state"] == "clear"
    assert cmp["closure_metrics"]["newly_judged_rate"] == 1.0
    assert cmp["closure_metrics"]["newly_judged_denominator"] == 1


def test_cannot_to_cannot_stays_unknown():
    before = report("b1", photos=(photo("挂装正面"),),
                    cannots=(cannot("HG-001", camera="挂装正面"),
                             cannot("MD-004", action=Action.HUMAN, camera="挂装正面", category="模特")))
    after = report("a1", photos=(photo("挂装正面"),),
                   cannots=(cannot("HG-001", camera="挂装正面"),
                            cannot("MD-004", action=Action.HUMAN, camera="挂装正面", category="模特")),
                   at=day(2))
    items = bucket(compare(before, after), "still_unknown")
    assert "照片问题" in items["HG-001"]["note"]
    assert "需人工确认" in items["MD-004"]["note"]


def test_camera_blocked_newly_judged_stays_in_denominator():
    """被机位拦下的"新可判"不涨分子，但仍留在补拍率分母里（分母口径见 F10 §四.2）。"""
    before = report("b1", photos=(photo("挂装正面"),),
                    cannots=(cannot("HG-001", camera="挂装正面"),))
    after = report("a1", photos=(photo("侧挂区"),), at=day(1))
    cmp = compare(before, after)

    assert bucket(cmp, "not_comparable")["HG-001"]["after_state"] == "clear"
    assert cmp["counts"]["newly_judged"] == 0
    assert cmp["closure_metrics"]["newly_judged_denominator"] == 1
    assert cmp["closure_metrics"]["newly_judged_rate"] == 0.0


# ───────────────────────── ④ 机位不同 ─────────────────────────

def test_camera_mismatch_blocks_closure_claim():
    """前一轮判出问题、复拍换了另一个机位拍"没问题"——不许宣布已整改。"""
    before = report("b1", photos=(photo("挂装正面"),), findings=(finding("HG-003", "2026-09-22"),))
    after = report("a1", photos=(photo("侧挂区"),), at=day(3))
    cmp = compare(before, after)

    assert cmp["resolved"] == []
    item = bucket(cmp, "not_comparable")["HG-003"]
    assert item["before_state"] == "finding" and item["after_state"] == "clear"
    assert "机位不同" in item["note"]
    assert cmp["closure_metrics"]["resolution_rate"] is None, "无可比样本时不硬算整改率"

    # 同一机位则恢复正常判定
    same = compare(before, report("a2", photos=(photo("挂装正面"),), at=day(3)))
    assert [i["rule_id"] for i in same["resolved"]] == ["HG-003"]


def test_bad_news_survives_different_camera():
    """机位不同只拦"好消息"：复拍仍报同一问题，照旧算未整改。"""
    before = report("b1", photos=(photo("挂装正面"),), findings=(finding("HG-003", "2026-09-22"),))
    after = report("a1", photos=(photo("侧挂区"),),
                   findings=(finding("HG-003", "2026-09-26", camera="侧挂区"),), at=day(1))
    cmp = compare(before, after)
    assert [i["rule_id"] for i in cmp["still_open"]] == ["HG-003"]
    assert cmp["not_comparable"] == []


# ───────────────────────── ⑤ 门店不同 ─────────────────────────

def test_different_store_nulls_both_rates():
    before = report("b1", store="SH-0123", photos=(photo("挂装正面"),),
                    findings=(finding("HG-003", "2026-09-22"),),
                    cannots=(cannot("HG-001", camera="挂装正面"),))
    after = report("a1", store="SH-9999", photos=(photo("挂装正面"),))
    cmp = compare(before, after)

    assert cmp["same_store"] is False
    assert cmp["counts"]["resolution_rate"] is None
    assert cmp["closure_metrics"]["resolution_rate"] is None
    assert cmp["closure_metrics"]["newly_judged_rate"] is None, "跨门店时补拍后新可判率同样无意义"
    assert cmp["closure_metrics"]["metrics_reliable"] is False
    warning = next(w for w in cmp["warnings"] if "门店编号不同" in w)
    assert "SH-0123" in warning and "整改率与补拍后新可判率均不计算" in warning
    assert cmp["counts"]["resolved"] == 1, "明细照常给出，只是不跨门店算率"


def test_missing_store_id_is_not_same_store():
    before = report("b1", store="", photos=(photo("挂装正面"),))
    after = report("a1", store="", photos=(photo("挂装正面"),))
    cmp = compare(before, after)
    assert cmp["same_store"] is False
    assert cmp["closure_metrics"]["metrics_reliable"] is False
    assert any("缺少门店编号" in w and "均不计算" in w for w in cmp["warnings"])


# ───────────── ② 完备性护栏（防"缺机位 → 静默算已整改"的假闭环）─────────────

def test_metrics_reliable_true_for_clean_same_store_pair():
    before = report("b1", photos=(photo("挂装正面"),), findings=(finding("HG-003", "2026-09-22"),))
    after = report("a1", photos=(photo("挂装正面"),), at=day(3))
    cmp = compare(before, after)

    assert CHECK_RULES == 27
    assert cmp["closure_metrics"]["metrics_reliable"] is True
    assert cmp["warnings"] == []
    markdown = render_markdown(cmp)
    lines = _rate_lines(markdown)
    assert len(lines) == 2 and all("⚠ 不可作为结论" not in line for line in lines)
    assert "metrics_reliable` = **true**" in markdown


def test_incomplete_report_marks_metrics_unreliable():
    """报告账目对不上（裁剪过的报告）→ 明确降级，不许拿它当闭环结论。"""
    before = report("b1", photos=(photo("挂装正面"),), findings=(finding("HG-003", "2026-09-22"),))
    after = report("a1", photos=(photo("挂装正面"),), at=day(3), total_rules=24)
    cmp = compare(before, after)

    assert cmp["closure_metrics"]["metrics_reliable"] is False
    warning = next(w for w in cmp["warnings"] if "不完整" in w)
    assert "整改率与补拍率仅供参考，不可作为扣罚依据" in warning
    assert "total_rules=24" in warning and f"检查项数 {CHECK_RULES}" in warning
    assert cmp["counts"]["resolved"] == 1, "率照常算出来，但标明不可作为结论"

    markdown = render_markdown(cmp)
    lines = _rate_lines(markdown)
    assert len(lines) == 2 and all("⚠ 不可作为结论" in line for line in lines), "两个率后面都要标"
    assert "metrics_reliable` = **false**" in markdown


def test_rules_version_mismatch_marks_metrics_unreliable():
    before = report("b1", photos=(photo("挂装正面"),), findings=(finding("HG-003", "2026-09-22"),))
    after = report("a1", photos=(photo("挂装正面"),), at=day(3), rules_version="1.0.0")
    cmp = compare(before, after)

    assert cmp["closure_metrics"]["metrics_reliable"] is False
    assert any(f"rules_version=1.0.0 ≠ 当前规则库 {RULES_VERSION}" in w for w in cmp["warnings"])
    assert "⚠ 不可作为结论" in render_markdown(cmp)

    same_version = compare(before, report("a2", photos=(photo("挂装正面"),), at=day(3)))
    assert same_version["closure_metrics"]["metrics_reliable"] is True


# ───────────────────────── ⑥ 疑似不进分母 ─────────────────────────

def test_suspect_never_enters_resolution_rate():
    before = report("b1", photos=(photo("挂装正面"), photo("叠装中岛", "p2")),
                    findings=(finding("HG-003", "2026-09-22"),
                              finding("DP-002", "2026-09-22", camera="叠装中岛")),
                    suspects=(finding("HG-004", "2026-09-22", status=Status.SUSPECT),),
                    at=NOW)
    after = report("a1", photos=(photo("挂装正面"), photo("叠装中岛", "p2")),
                   findings=(finding("DP-002", "2026-09-28", camera="叠装中岛"),),
                   at=day(5))
    cmp = compare(before, after)

    assert cmp["counts"]["resolved"] == 1 and cmp["counts"]["still_open"] == 1
    assert cmp["counts"]["suspect_involved"] == 1
    assert cmp["closure_metrics"]["resolution_denominator"] == 2, "疑似不进分母"
    assert cmp["counts"]["resolution_rate"] == 0.5
    suspect_item = bucket(cmp, "suspect_involved")["HG-004"]
    assert suspect_item["after_state"] == "clear" and "不计入" in suspect_item["note"]


def test_new_issues_and_suspect_are_out_of_denominator():
    before = report("b1", photos=(photo("挂装正面"),), at=NOW)
    after = report("a1", photos=(photo("挂装正面"),),
                   findings=(finding("HG-003", "2026-09-28"),), at=day(2))
    cmp = compare(before, after)
    assert [i["rule_id"] for i in cmp["new_issues"]] == ["HG-003"]
    assert bucket(cmp, "new_issues")["HG-003"]["deadline"] == "2026-09-28", "新增问题取本轮期限"
    assert cmp["closure_metrics"]["resolution_denominator"] == 0
    assert cmp["counts"]["resolution_rate"] is None


# ───────────────────────── 状态归一（六个取值）─────────────────────────

def test_rule_state_covers_six_values():
    rpt = report("b1",
                 photos=(photo("挂装正面"),),
                 findings=(finding("HG-003", "2026-09-22"),),
                 suspects=(finding("HG-004", "2026-09-22", status=Status.SUSPECT),),
                 cannots=(cannot("HG-001", camera="挂装正面"),
                          cannot("MD-004", action=Action.HUMAN, category="模特")))
    seen = {
        "finding": rule_state(rpt, "HG-003"),
        "suspect": rule_state(rpt, "HG-004"),
        "clear": rule_state(rpt, "DP-002"),          # 与问题同时成立的规则，未提及 = 判为无问题
        "cannot_retake": rule_state(rpt, "HG-001"),
        "cannot_human": rule_state(rpt, "MD-004"),
        "not_covered": rule_state(rpt, "XX-999"),     # 不在规则库里
    }
    assert set(seen.values()) == set(STATES), seen


# ───────────────────────── 渲染与服务端 ─────────────────────────

def test_render_markdown_has_sections_and_caveats():
    before = report("b1", photos=(photo("挂装正面"), photo("叠装中岛", "p2")),
                    findings=(finding("HG-003", "2026-09-22"),
                              finding("DP-002", "2026-09-22", camera="叠装中岛")),
                    cannots=(cannot("HG-001", camera="挂装正面"),))
    after = report("a1", photos=(photo("挂装正面"), photo("叠装中岛", "p2")),
                   findings=(finding("DP-002", "2026-09-28", camera="叠装中岛"),), at=day(5))
    markdown = render_markdown(compare(before, after))

    for heading in ("## 概览", "## 已整改", "## 未整改", "## 补拍后新可判", "## 新增问题",
                    "## 仍判不了", "## 疑似", "## 不可比", "## 口径说明"):
        assert heading in markdown, f"缺少小节 {heading}"
    assert "逾期 3 天" in markdown
    assert "整改率 = resolved / (resolved + still_open)" in markdown
    assert "分母**不含** suspect" in markdown


def test_compare_endpoint_returns_same_json(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import agent.server as server_mod

    before = report("insp_before", photos=(photo("挂装正面"),),
                    findings=(finding("HG-003", "2026-09-22"),))
    after = report("insp_after", photos=(photo("挂装正面"),), at=day(3))
    inspections = tmp_path / "inspections"
    inspections.mkdir(parents=True)
    for rpt in (before, after):
        (inspections / f"{rpt.inspection_id}.json").write_text(rpt.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(server_mod.settings, "data_dir", tmp_path)

    with TestClient(server_mod.app) as client:
        response = client.get("/api/inspections/insp_before/compare/insp_after")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["counts"]["resolved"] == 1
        assert body["same_store"] is True
        assert set(CATEGORIES) <= set(body)
        assert body["closure_metrics"]["resolution_rate"] == 1.0

        missing = client.get("/api/inspections/insp_before/compare/insp_missing")
        assert missing.status_code == 404
        assert missing.json()["detail"]["code"] == "NOT_FOUND"


@pytest.mark.parametrize("name", CATEGORIES)
def test_every_category_key_present(name):
    cmp = compare(report("b1"), report("a1", at=day(1)))
    assert name in cmp and isinstance(cmp[name], list)
    assert name in cmp["counts"]


# ───────────────────────── CLI 自动挑复拍 ─────────────────────────

def _index(cfg, rows) -> None:
    cfg.ensure_dirs()
    with (cfg.data_dir / "index.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_pick_after_chooses_nearest_later_record_of_same_store(tmp_path):
    from agent.cli import _pick_after
    from agent.config import Settings

    cfg = Settings(provider="mock", data_dir=tmp_path)
    _index(cfg, [
        {"inspection_id": "a", "store_id": "SH-1", "submitted_at": "2026-09-21T09:00:00", "result": "无法判断"},
        {"inspection_id": "c", "store_id": "SH-1", "submitted_at": "2026-09-23T09:00:00", "result": "无法判断"},
        {"inspection_id": "d", "store_id": "SH-2", "submitted_at": "2026-09-22T09:00:00", "result": "合规"},
        {"inspection_id": "b", "store_id": "SH-1", "submitted_at": "2026-09-25T09:00:00", "result": "无法判断"},
    ])
    before = report("a", store="SH-1", at=datetime(2026, 9, 21, 9, 0, 0))
    assert _pick_after(before, cfg) == "c", "应选同门店、晚于 before 的最近一次（不是最晚的 b）"


def test_pick_after_lists_store_records_when_nothing_found(tmp_path):
    from agent.cli import _pick_after
    from agent.config import Settings
    from agent.pipeline import PipelineError

    cfg = Settings(provider="mock", data_dir=tmp_path)
    _index(cfg, [
        {"inspection_id": "a", "store_id": "SH-1", "submitted_at": "2026-09-21T09:00:00", "result": "无法判断"},
        {"inspection_id": "old", "store_id": "SH-1", "submitted_at": "2026-09-19T09:00:00", "result": "无法判断"},
    ])
    before = report("a", store="SH-1", at=datetime(2026, 9, 21, 9, 0, 0))
    with pytest.raises(PipelineError) as excinfo:
        _pick_after(before, cfg)
    assert excinfo.value.code == "NOT_FOUND"
    assert "没有晚于" in excinfo.value.message
    assert "old" in excinfo.value.message, "错误信息必须列出该门店现有记录"
