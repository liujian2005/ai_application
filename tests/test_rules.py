"""规则库校验测试：observation 只能出现在 vlm_* 上、必需机位必须是合法机位（Schema §3）。

校验失败必须让服务拒绝启动（RuleLibError），因此这里既测"合法规则库能加载"，
也测"写错就炸"。
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from agent.contract import Camera, Method, Severity
from agent.rules import RuleLibError, load_rules

ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = ROOT / "agent" / "rules.yaml"


@pytest.fixture()
def raw_rules() -> dict:
    # 每个用例拿独立副本：用例会故意写坏规则库，不能污染其他用例
    return copy.deepcopy(yaml.safe_load(RULES_PATH.read_text(encoding="utf-8")))


@pytest.fixture()
def ruleset():
    return load_rules()


def _rule(doc: dict, rule_id: str) -> dict:
    return next(item for item in doc["rules"] if item["id"] == rule_id)


def _write(tmp_path: Path, doc: dict) -> Path:
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def test_rules_library_loads(ruleset):
    assert len(ruleset.rules) == 31, "改动不得增删规则（A4 只是拆分口径，总数仍为 31）"
    assert len(ruleset.check_rules) == 27
    assert ruleset.version


def test_observation_count_only_allowed_on_vlm_rules(tmp_path, raw_rules):
    _rule(raw_rules, "DP-002")["observation"] = "count"       # DP-002 是 cv_geometry
    with pytest.raises(RuleLibError, match="observation"):
        load_rules(_write(tmp_path, raw_rules))


def test_unknown_observation_value_is_rejected(tmp_path, raw_rules):
    _rule(raw_rules, "DP-001")["observation"] = "color"
    with pytest.raises(RuleLibError, match="observation"):
        load_rules(_write(tmp_path, raw_rules))


def test_required_cameras_must_be_contract_cameras(tmp_path, raw_rules):
    raw_rules["meta"]["required_cameras"] = [*raw_rules["meta"]["required_cameras"], "大厅"]
    with pytest.raises(RuleLibError, match="required_cameras"):
        load_rules(_write(tmp_path, raw_rules))


def test_shipped_ruleset_carries_required_cameras(ruleset):
    assert ruleset.required_cameras == ("橱窗模特", "挂装正面", "叠装中岛", "鞋包配件", "通道与消防")
    for camera in ruleset.required_cameras:
        assert Camera(camera)                                   # 必须是契约里的合法机位


def test_shipped_observation_field(ruleset):
    assert ruleset.get("DP-001").observation == "count"
    observed = {rule.id for rule in ruleset.rules if rule.observation}
    assert observed == {"DP-001"}
    for rule in ruleset.rules:
        if rule.observation:
            assert rule.method in (Method.VLM_LOCAL, Method.VLM_SEMANTIC)


# ───────────────────────── 六项口径对齐落点 ─────────────────────────

def test_price_tag_rules_are_closeup_only(ruleset):
    assert ruleset.get("PT-001").cameras == ("价签近景",)
    assert ruleset.get("PT-002").cameras == ("价签近景", "挂装近景")
    assert ruleset.get("PT-003").cameras == ("价签近景",)


def test_dropped_tag_severity_is_low(ruleset):
    assert ruleset.get("MD-003").severity == Severity.LOW


def test_falling_vs_overhang_are_split(ruleset):
    overhang, floor = ruleset.get("DP-004"), ruleset.get("CS-006")
    assert "悬出层板" in overhang.statement and "落地" not in overhang.statement
    assert "落地" in floor.statement and "悬出" not in floor.statement
    assert "落地" in floor.statement and "杂物" not in floor.statement
