"""规则库加载与校验。

契约见 docs/prd/00-foundation/数据模型与规则库Schema.md §2/§3。
校验失败必须让服务拒绝启动（RuleLibError），而不是带病判定。
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .contract import Camera, Method, Severity

GATE_CATEGORY = "照片有效性"
CHECK_CATEGORIES = ("挂装", "叠装", "模特", "鞋包配件", "价签", "清洁与安全")
ALL_CATEGORIES = (GATE_CATEGORY,) + CHECK_CATEGORIES
CATEGORY_PREFIX = {
    "照片有效性": "PH",
    "挂装": "HG",
    "叠装": "DP",
    "模特": "MD",
    "鞋包配件": "SH",
    "价签": "PT",
    "清洁与安全": "CS",
}
_ID_RE = re.compile(r"^(PH|HG|DP|MD|SH|PT|CS)-\d{3}$")
_MIN_RULES = 20
_VLM_METHODS = (Method.VLM_LOCAL, Method.VLM_SEMANTIC)
_OBSERVATIONS = ("count",)
_DEFAULT_PATH = Path(__file__).resolve().parent / "rules.yaml"


class RuleLibError(Exception):
    """规则库非法。宁可拒绝启动，也不输出不一致的判定。"""


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    title: str
    statement: str
    source: str
    severity: Severity
    method: Method
    cameras: tuple[str, ...]
    applicable: dict = field(default_factory=dict)
    threshold: dict = field(default_factory=dict)
    observation: str | None = None
    on_low_confidence: str = "suspect"
    requires_human: bool = False
    remediation: str = ""
    configurable: bool = False
    notes: str = ""

    @property
    def is_gate(self) -> bool:
        return self.category == GATE_CATEGORY

    @property
    def is_human(self) -> bool:
        return self.method == Method.HUMAN

    @property
    def min_quality(self) -> str:
        return str(self.applicable.get("min_quality", "ok"))

    @property
    def min_px_per_item(self) -> int:
        try:
            return int(self.applicable.get("min_px_per_item", 0) or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def brand_param_keys(self) -> tuple[str, ...]:
        keys = self.applicable.get("brand_params") or ()
        return tuple(str(k) for k in keys)


@dataclass(frozen=True)
class RuleSet:
    version: str
    updated: str
    brand_params: dict
    rules: tuple[Rule, ...]
    required_cameras: tuple[str, ...] = ()

    def by_category(self) -> dict[str, list[Rule]]:
        out: dict[str, list[Rule]] = {c: [] for c in ALL_CATEGORIES}
        for rule in self.rules:
            out.setdefault(rule.category, []).append(rule)
        return out

    def get(self, rule_id: str) -> Rule:
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        raise KeyError(rule_id)

    def for_camera(self, camera: str) -> list[Rule]:
        """空 cameras 视为任意机位；'未指定' 只匹配任意机位规则。"""
        cam = (camera or "").strip()
        out = []
        for rule in self.rules:
            if not rule.cameras:
                out.append(rule)
            elif cam and cam in rule.cameras:
                out.append(rule)
        return out

    @property
    def check_rules(self) -> tuple[Rule, ...]:
        return tuple(r for r in self.rules if not r.is_gate)

    @property
    def gate_rules(self) -> tuple[Rule, ...]:
        return tuple(r for r in self.rules if r.is_gate)

    def ids(self) -> set[str]:
        return {r.id for r in self.rules}


def _as_rule(raw: dict, index: int) -> Rule:
    if not isinstance(raw, dict):
        raise RuleLibError(f"rules[{index}] 不是字典")
    try:
        severity = Severity(str(raw["severity"]).strip())
    except KeyError as exc:
        raise RuleLibError(f"rules[{index}] 缺少字段 {exc}") from exc
    except ValueError as exc:
        raise RuleLibError(f"rules[{index}].severity 非法：{raw.get('severity')}") from exc
    try:
        method = Method(str(raw["method"]).strip())
    except ValueError as exc:
        raise RuleLibError(f"rules[{index}].method 非法：{raw.get('method')}") from exc

    cameras = raw.get("cameras") or ()
    if not isinstance(cameras, (list, tuple)):
        raise RuleLibError(f"rules[{index}].cameras 必须是列表")

    observation = raw.get("observation")
    observation = str(observation).strip() if observation is not None else None
    if observation is not None and observation not in _OBSERVATIONS:
        raise RuleLibError(f"rules[{index}].observation 非法：{observation}（可选 {list(_OBSERVATIONS)}）")

    return Rule(
        id=str(raw.get("id", "")).strip(),
        category=str(raw.get("category", "")).strip(),
        title=str(raw.get("title", "")).strip(),
        statement=str(raw.get("statement", "")).strip(),
        source=str(raw.get("source", "")).strip(),
        severity=severity,
        method=method,
        cameras=tuple(str(c).strip() for c in cameras),
        applicable=dict(raw.get("applicable") or {}),
        threshold=dict(raw.get("threshold") or {}),
        observation=observation or None,
        on_low_confidence=str(raw.get("on_low_confidence", "suspect")).strip(),
        requires_human=bool(raw.get("requires_human", False)),
        remediation=str(raw.get("remediation", "")).strip(),
        configurable=bool(raw.get("configurable", False)),
        notes=str(raw.get("notes", "")).strip(),
    )


def validate(ruleset: RuleSet) -> list[str]:
    """返回错误列表（空表示通过）。规则见 Schema §3。"""
    errors: list[str] = []
    seen: set[str] = set()

    for rule in ruleset.rules:
        rid = rule.id
        if not _ID_RE.match(rid):
            errors.append(f"{rid or '(空 id)'}: id 格式非法，应为 类别前缀-三位数字")
        if rid in seen:
            errors.append(f"{rid}: id 重复")
        seen.add(rid)

        if rule.category not in ALL_CATEGORIES:
            errors.append(f"{rid}: category 非法：{rule.category}")
        else:
            prefix = CATEGORY_PREFIX[rule.category]
            if not rid.startswith(prefix + "-"):
                errors.append(f"{rid}: id 前缀与 category「{rule.category}」不匹配（应 {prefix}-）")

        if rule.severity == Severity.HIGH and not rule.requires_human:
            errors.append(f"{rid}: severity=高 必须 requires_human=true")

        if rule.is_human and rule.threshold:
            errors.append(f"{rid}: method=human 不应声明 threshold（照片无法判定，阈值无意义）")

        if not rule.statement:
            errors.append(f"{rid}: statement 不能为空")
        if not rule.source.startswith("项目要求.md"):
            errors.append(f"{rid}: source 必须溯源到《项目要求.md》，当前：{rule.source or '(空)'}")
        if not rule.remediation:
            errors.append(f"{rid}: remediation 不能为空")

        if rule.on_low_confidence not in {"suspect", "human", "cannot_judge"}:
            errors.append(f"{rid}: on_low_confidence 非法：{rule.on_low_confidence}")

        if rule.observation and rule.method not in _VLM_METHODS:
            errors.append(f"{rid}: observation={rule.observation} 只允许出现在 method=vlm_* 的规则上"
                          f"（当前 method={rule.method.value}）：模型只报观察量、引擎判合规仅对语义层成立")

        if rule.min_quality not in {"ok", "warn", "fail"}:
            errors.append(f"{rid}: applicable.min_quality 非法：{rule.min_quality}")

        for key in rule.brand_param_keys:
            if key not in ruleset.brand_params:
                errors.append(f"{rid}: applicable.brand_params 引用未定义参数「{key}」")
        if rule.configurable and not rule.brand_param_keys:
            errors.append(f"{rid}: configurable=true 但未声明任何 brand_params")

    if len(ruleset.rules) < _MIN_RULES:
        errors.append(f"规则总数 {len(ruleset.rules)} < {_MIN_RULES}（覆盖度不足）")
    for category in ALL_CATEGORIES:
        if not any(r.category == category for r in ruleset.rules):
            errors.append(f"类别「{category}」没有任何规则")

    for camera in ruleset.required_cameras:
        try:
            Camera(camera)
        except ValueError:
            errors.append(f"meta.required_cameras 含非法机位「{camera}」，"
                          f"合法取值：{[c.value for c in Camera]}")

    return errors


def load_rules(path: str | Path | None = None) -> RuleSet:
    src = Path(path) if path else _DEFAULT_PATH
    if not src.exists():
        raise RuleLibError(f"规则库文件不存在：{src}")
    try:
        raw = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise RuleLibError(f"规则库 YAML 解析失败：{exc}") from exc

    meta = raw.get("meta") or {}
    rules = tuple(_as_rule(item, i) for i, item in enumerate(raw.get("rules") or []))
    ruleset = RuleSet(
        version=str(meta.get("rules_version", "")).strip(),
        updated=str(meta.get("updated", "")).strip(),
        brand_params=dict(meta.get("brand_params") or {}),
        rules=rules,
        required_cameras=tuple(str(c).strip() for c in (meta.get("required_cameras") or ())),
    )
    errors = validate(ruleset)
    if errors:
        raise RuleLibError("规则库校验失败：\n  - " + "\n  - ".join(errors))
    if not ruleset.version:
        raise RuleLibError("规则库缺少 meta.rules_version")
    return ruleset


def apply_overrides(ruleset: RuleSet, overrides: dict) -> RuleSet:
    """品牌参数覆盖（不改规则文件）。用于多品牌/试算。"""
    if not overrides:
        return ruleset
    merged = dict(ruleset.brand_params)
    merged.update(overrides)
    return RuleSet(version=ruleset.version, updated=ruleset.updated,
                   brand_params=merged, rules=ruleset.rules,
                   required_cameras=ruleset.required_cameras)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="规则库校验与查看")
    parser.add_argument("--check", action="store_true", help="校验规则库（失败退出码 1）")
    parser.add_argument("--list", action="store_true", help="列出全部规则")
    parser.add_argument("--path", default=None, help="规则库路径")
    args = parser.parse_args(argv)

    try:
        ruleset = load_rules(args.path)
    except RuleLibError as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"[OK] 规则库 v{ruleset.version}（更新于 {ruleset.updated}）"
          f"：共 {len(ruleset.rules)} 条 = 门控 {len(ruleset.gate_rules)} + 检查项 {len(ruleset.check_rules)}")
    counts = {c: len(v) for c, v in ruleset.by_category().items()}
    print("     类别分布：" + "，".join(f"{k} {v}" for k, v in counts.items()))
    if ruleset.required_cameras:
        print("     必需机位（缺一即整店“无法判断：材料不全”）：" + "、".join(ruleset.required_cameras))

    if args.list:
        print()
        print(f"{'ID':<8}{'类别':<10}{'严重度':<6}{'方法':<14}{'机位':<20}标题")
        for rule in ruleset.rules:
            cams = "/".join(rule.cameras) if rule.cameras else "任意"
            print(f"{rule.id:<8}{rule.category:<10}{rule.severity.value:<6}{rule.method.value:<14}"
                  f"{cams[:18]:<20}{rule.title}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
