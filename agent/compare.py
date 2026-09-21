"""整改闭环：同一门店两次检查的前后对照（复拍再判）。

**纯只读分析**：只读两份已落库的 `Report`，不重新判图、不引入新状态、不改契约模型。
对外只有两个入口：`compare(before, after)` 与 `render_markdown(cmp)`。

三条口径约束（完整口径见 docs/prd/10-features/F10-整改闭环与复拍核验.md）：
1. **机位不可比不得宣布闭环**：`resolved / newly_judged` 这类"好消息"必须有可比机位背书，
   否则一律降级 `not_comparable`——不许用别处的照片宣布"已整改"（CONTEXT.md 准则三）。
   坏消息（仍未整改 / 新增 / 仍判不了）不需要机位背书：问题在复拍里被报出来就是事实。
2. **疑似不计分**：任一环节为 `suspect` 的规则一律归 `suspect_involved`，不进整改率分母。
3. **跨门店不硬算**：门店编号不同（或缺失）时整改率与补拍后新可判率**都为 `null`**，并写 warning。

另有**完备性护栏**（不改契约模型，只在运行时检测并降级）：`resolved` 依赖"后一轮没提到 = 判为无问题"，
这只在本项目引擎（判不了必然写 `cannot_judge`、三分类并集覆盖全部检查项）下成立。
若某份报告的 `summary.total_rules` 与当前规则库检查项数不符、或 `rules_version` 与当前库不一致，
就写 warning 并把 `closure_metrics.metrics_reliable` 置 `false`（两项率只能用于定位问题）。
"""
from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache

from .contract import Action, CannotJudge, Finding, Report
from .rules import Rule, RuleSet, load_rules

# 单条规则的六种状态（见 F10 §状态归一）
STATES = ("finding", "suspect", "clear", "cannot_retake", "cannot_human", "not_covered")

# 过渡分类（见 F10 §过渡分类表）
CATEGORIES = ("resolved", "still_open", "new_issues", "newly_judged",
              "still_unknown", "suspect_involved", "not_comparable")

# 渲染顺序与标题（与 F10 §输出形态一致）
_SECTIONS = (
    ("resolved", "已整改"),
    ("still_open", "未整改"),
    ("newly_judged", "补拍后新可判"),
    ("new_issues", "新增问题"),
    ("still_unknown", "仍判不了"),
    ("suspect_involved", "疑似（未确认，不计入）"),
    ("not_comparable", "不可比"),
)

_CANNOT = ("cannot_retake", "cannot_human")
_NO_NEWS = ("clear", "not_covered")           # 两轮都无问题：没有变化就没有对照项
_CLAIMS_CLOSURE = ("resolved", "newly_judged")  # 只有"好消息"需要机位可比背书
_SEVERITY_RANK = {"高": 0, "中": 1, "低": 2}


@lru_cache(maxsize=1)
def default_ruleset() -> RuleSet:
    return load_rules()


# ─────────────────────────── 状态归一 ───────────────────────────

def _find(report: Report, rule_id: str) -> Finding | CannotJudge | None:
    for finding in report.findings:
        if finding.rule_id == rule_id:
            return finding
    for suspect in report.suspects:
        if suspect.rule_id == rule_id:
            return suspect
    for item in report.cannot_judge:
        if item.rule_id == rule_id:
            return item
    return None


def rule_state(report: Report, rule_id: str, ruleset: RuleSet | None = None) -> str:
    """单条规则在**这一轮**报告里的状态，取值为 STATES 六个之一。"""
    for finding in report.findings:
        if finding.rule_id == rule_id:
            return "finding"
    for suspect in report.suspects:
        if suspect.rule_id == rule_id:
            return "suspect"
    for item in report.cannot_judge:
        if item.rule_id == rule_id:
            return "cannot_retake" if item.action == Action.RETAKE else "cannot_human"
    # 三类都没提到：本轮判为无问题。但若该规则根本不在规则库里（例如规则版本不同），
    # 就不能说"本轮判过它"，只能记"本轮未覆盖"。
    known = (ruleset or default_ruleset()).ids()
    return "clear" if rule_id in known else "not_covered"


def _mentioned_ids(report: Report) -> list[str]:
    ids: list[str] = []
    for entity in list(report.findings) + list(report.suspects) + list(report.cannot_judge):
        if entity.rule_id not in ids:
            ids.append(entity.rule_id)
    return ids


def _cameras_of(report: Report) -> list[str]:
    cameras: list[str] = []
    for photo in report.photos:
        camera = (photo.camera or "").strip()
        if camera and camera not in cameras:
            cameras.append(camera)
    return cameras


def _candidate_cameras(report: Report, rule: Rule | None) -> set[str] | None:
    """该规则在本轮报告里"可能被拍到"的机位。None = 任意机位规则，不参与机位可比性判断。"""
    if rule is None or not rule.cameras:
        return None
    present = set(_cameras_of(report))
    return {camera for camera in rule.cameras if camera in present}


def _camera_mismatch(before_cams: set[str] | None, after_cams: set[str] | None) -> bool:
    """两轮的候选机位是否"对不上"。

    - 两轮都没有该机位的照片：无从判断，不算"机位不同"（交给状态表）；
    - 两轮都有：完全没有交集才算机位不同（只要有一个共同机位，对照仍成立）；
    - 前一轮有、复拍完全没有拍该机位：复拍没覆盖 → 机位不同。
    """
    if before_cams is None or after_cams is None:
        return False
    if not before_cams and not after_cams:
        return False
    if before_cams and after_cams:
        return not (before_cams & after_cams)
    return bool(before_cams) and not after_cams


def _camera_note(before_cams: set[str] | None, after_cams: set[str] | None) -> str:
    def show(cams: set[str] | None) -> str:
        return "、".join(sorted(cams)) if cams else "无"

    return f"机位不同：前一轮候选机位 {show(before_cams)}，复拍候选机位 {show(after_cams)}，两次看的位置对不上"


# ─────────────────────────── 过渡分类 ───────────────────────────

def _categorise(before_state: str, after_state: str) -> str:
    """严格按 F10 的过渡分类表；表中未列出的组合一律保守归入 not_comparable。"""
    if before_state == "suspect" or after_state == "suspect":
        return "suspect_involved"
    if before_state == "finding":
        if after_state == "clear":
            return "resolved"
        if after_state == "finding":
            return "still_open"
        if after_state in _CANNOT:
            return "still_unknown"
    if before_state in _NO_NEWS and after_state == "finding":
        return "new_issues"
    if before_state in _CANNOT:
        if after_state in ("finding", "clear"):
            return "newly_judged"
        if after_state in _CANNOT:
            return "still_unknown"
    return "not_comparable"


def _unmapped_note(before_state: str, after_state: str, rule: Rule | None) -> str:
    if rule is None:
        return (f"规则不在当前规则库（前一轮 {before_state} → 本轮 {after_state}），"
                "无法取到机位与标准，不作为对照项")
    return (f"判定表未覆盖的组合（{before_state} → {after_state}），保守归入不可比，不计入整改率")


# ─────────────────────────── 期限与文本 ───────────────────────────

def _as_day(text: str | None) -> date | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw).date()
    except ValueError:
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            return None


def _days_late(deadline: str | None, submitted_at: str | None) -> int | None:
    """逾期天数 = 复拍提交日 − 整改期限；期限当天算不逾期。无法解析返回 None。"""
    due, submitted = _as_day(deadline), _as_day(submitted_at)
    if due is None or submitted is None:
        return None
    return (submitted - due).days


def _clip(text: str | None, limit: int = 60) -> str:
    raw = " ".join(str(text or "").split())
    return raw if len(raw) <= limit else raw[: limit - 1] + "…"


def _location(entity: Finding | CannotJudge | None) -> str | None:
    if entity is None:
        return None
    if isinstance(entity, Finding):
        return entity.region or entity.camera or None
    return entity.camera or None


def _note_for(category: str, before_state: str, after_state: str,
              before_entity: Finding | CannotJudge | None,
              after_entity: Finding | CannotJudge | None,
              deadline: str | None, overdue_days: int | None,
              extra: str | None = None) -> str:
    parts: list[str] = []
    if category == "resolved":
        parts.append("复拍未再发现该问题")
        if isinstance(before_entity, Finding):
            parts.append(f"前一轮：{_clip(before_entity.issue)}")
    elif category == "still_open":
        parts.append("复拍仍报同一问题（未整改或复发）")
        if overdue_days is None:
            parts.append("两次报告的期限/提交时间无法解析，逾期情况未知" if deadline else "前一轮未给出整改期限")
        elif overdue_days > 0:
            parts.append(f"整改期限 {deadline} 已过，逾期 {overdue_days} 天")
        else:
            parts.append(f"整改期限 {deadline}，尚未逾期")
    elif category == "still_unknown":
        if after_state == "cannot_retake":
            parts.append("复拍后仍判不了：照片问题（需继续补拍）")
        else:
            parts.append("复拍后仍判不了：需人工确认（照片判不了）")
        if isinstance(after_entity, CannotJudge):
            parts.append(f"本轮原因：{_clip(after_entity.reason, 80)}")
    elif category == "new_issues":
        parts.append("上一轮未见，本轮新增")
        if isinstance(after_entity, Finding):
            parts.append(_clip(after_entity.issue))
    elif category == "newly_judged":
        origin = "照片问题" if before_state == "cannot_retake" else "需人工"
        verdict = "本轮判为无问题" if after_state == "clear" else "本轮判为问题"
        parts.append(f"上一轮因{origin}无法判断，补拍后终于可判：{verdict}")
    elif category == "suspect_involved":
        if before_state == "suspect" and after_state == "suspect":
            parts.append("两轮均为疑似（低置信度命中）")
        elif before_state == "suspect":
            parts.append(f"前一轮为疑似，本轮 {after_state}")
        else:
            parts.append(f"本轮为疑似（前一轮 {before_state}）")
        parts.append("疑似待督导确认，不计入门店问题，也不进整改率分母")
    if extra:
        parts.append(extra)
    return "；".join(parts) if parts else category


def _detail(rule_id: str, category: str, rule: Rule | None,
            before_entity: Finding | CannotJudge | None,
            after_entity: Finding | CannotJudge | None,
            before_state: str, after_state: str, deadline: str | None,
            overdue: bool, overdue_days: int | None, note: str) -> dict:
    severity = None
    if rule is not None:
        severity = rule.severity.value
    else:
        for entity in (before_entity, after_entity):
            if isinstance(entity, Finding):
                severity = entity.severity.value
                break

    title = (rule.title if rule else "") or ""
    if not title:
        for entity in (before_entity, after_entity):
            if entity is not None and entity.title:
                title = entity.title
                break
    rule_category = (rule.category if rule else "") or ""
    if not rule_category:
        for entity in (before_entity, after_entity):
            if entity is not None and entity.category:
                rule_category = entity.category
                break

    return {
        "rule_id": rule_id,
        "category": rule_category,
        "title": title or rule_id,
        "severity": severity,
        "before_state": before_state,
        "after_state": after_state,
        "region_before": _location(before_entity),
        "region_after": _location(after_entity),
        "deadline": deadline,
        "overdue": overdue,
        "overdue_days": overdue_days,
        "note": note,
    }


# ─────────────────────────── 对照主入口 ───────────────────────────

def _side(report: Report) -> dict:
    return {
        "inspection_id": report.inspection_id,
        "submitted_at": report.submitted_at,
        "result": report.result.value,
        "provider": report.provider,
        "rules_version": report.rules_version,
        "summary": report.summary.model_dump(),
        "cameras": _cameras_of(report),
        "evidence_sufficiency": report.evidence_sufficiency,
    }


def compare(before: Report, after: Report, ruleset: RuleSet | None = None) -> dict:
    """整改前 vs 复拍后的逐规则对照。纯只读：不写库、不改任何报告。"""
    ruleset = ruleset or default_ruleset()
    rules = {rule.id: rule for rule in ruleset.rules}

    warnings: list[str] = []
    before_store, after_store = before.store_id.strip(), after.store_id.strip()
    same_store = bool(before_store) and before_store == after_store
    if not same_store:
        if not before_store or not after_store:
            warnings.append("两次记录缺少门店编号，无法确认是否同一门店，整改率与补拍后新可判率均不计算")
        else:
            warnings.append(f"两次门店编号不同（{before_store} vs {after_store}），"
                            "整改率与补拍后新可判率均不计算")
    if before.rules_version != after.rules_version:
        warnings.append(f"两次规则库版本不同（{before.rules_version} vs {after.rules_version}）："
                        "标准已变更，对照仅供定位问题，历史结论不追溯改判")
    if (before.provider == "mock") != (after.provider == "mock"):
        warnings.append("两次检查一次为演示模式（mock）、一次为真实模型：结论不具可比性，"
                        "mock 不得与真实判定混用")
    if _as_day(after.submitted_at) and _as_day(before.submitted_at) \
            and _as_day(after.submitted_at) < _as_day(before.submitted_at):
        warnings.append("复拍报告的提交时间早于前一次检查：两次记录顺序可能颠倒，请确认 --compare/--after 是否写反")

    # 完备性护栏：resolved 依赖"后一轮没提到 = 判为无问题"，这条只有在本项目引擎
    # （判不了必然写 cannot_judge、三分类并集覆盖全部检查项）下才成立。契约里没有
    # "三分类必须完备"的强制约束，所以只能在运行时检测并降级，不能写成契约不变量。
    guard_notes: list[str] = []
    expected_rules = len(ruleset.check_rules)
    for label, side in (("前一次报告", before), ("复拍报告", after)):
        if side.summary.total_rules != expected_rules:
            guard_notes.append(f"{label} total_rules={side.summary.total_rules} ≠ 当前检查项数 {expected_rules}")
        if side.rules_version != ruleset.version:
            guard_notes.append(f"{label} rules_version={side.rules_version or '(空)'} ≠ 当前规则库 {ruleset.version}")
    if guard_notes:
        warnings.append("报告可能不完整/版本不一致，整改率与补拍率仅供参考，不可作为扣罚依据（"
                        + "；".join(guard_notes) + "）")
    metrics_reliable = same_store and not guard_notes

    rule_ids = [rule.id for rule in ruleset.check_rules]
    rule_ids += [rid for rid in _mentioned_ids(before) + _mentioned_ids(after) if rid not in rule_ids]

    buckets: dict[str, list[dict]] = {name: [] for name in CATEGORIES}
    before_cannot = 0

    for rule_id in rule_ids:
        before_state = rule_state(before, rule_id, ruleset)
        after_state = rule_state(after, rule_id, ruleset)
        if before_state in _NO_NEWS and after_state in _NO_NEWS:
            continue

        rule = rules.get(rule_id)
        before_entity, after_entity = _find(before, rule_id), _find(after, rule_id)
        before_cams = _candidate_cameras(before, rule)
        after_cams = _candidate_cameras(after, rule)
        mismatched = _camera_mismatch(before_cams, after_cams)

        category = _categorise(before_state, after_state)
        extra: str | None = None
        if category in _CLAIMS_CLOSURE and mismatched:
            category, extra = "not_comparable", _camera_note(before_cams, after_cams)
        elif category == "not_comparable":
            extra = _camera_note(before_cams, after_cams) if mismatched \
                else _unmapped_note(before_state, after_state, rule)

        deadline = None
        if isinstance(before_entity, Finding) and before_entity.suggested_deadline:
            deadline = before_entity.suggested_deadline
        elif isinstance(after_entity, Finding) and after_entity.suggested_deadline:
            deadline = after_entity.suggested_deadline

        overdue_days: int | None = None
        overdue = False
        if category == "still_open":
            late = _days_late(deadline, after.submitted_at)
            overdue_days = None if late is None else max(late, 0)
            overdue = bool(overdue_days)

        note = _note_for(category, before_state, after_state, before_entity, after_entity,
                         deadline, overdue_days, extra)
        buckets[category].append(_detail(rule_id, category, rule, before_entity, after_entity,
                                        before_state, after_state, deadline,
                                        overdue, overdue_days, note))
        if before_state in _CANNOT:
            before_cannot += 1

    for name, items in buckets.items():
        if name == "still_open":
            items.sort(key=lambda item: (0 if item["overdue"] else 1,
                                         _SEVERITY_RANK.get(item["severity"], 9), item["rule_id"]))
        else:
            items.sort(key=lambda item: (_SEVERITY_RANK.get(item["severity"], 9), item["rule_id"]))

    counts = {name: len(items) for name, items in buckets.items()}
    denominator = counts["resolved"] + counts["still_open"]
    resolution_rate = round(counts["resolved"] / denominator, 4) if denominator else None
    newly_judged_rate = round(counts["newly_judged"] / before_cannot, 4) if before_cannot else None
    if not same_store:
        # 跨门店：两个率都无从谈起，一律不硬算
        resolution_rate = newly_judged_rate = None
    overdue_count = sum(1 for item in buckets["still_open"] if item["overdue"])

    return {
        "before": _side(before),
        "after": _side(after),
        "store_id": before.store_id.strip() or after.store_id.strip(),
        "same_store": same_store,
        "warnings": warnings,
        "resolved": buckets["resolved"],
        "still_open": buckets["still_open"],
        "new_issues": buckets["new_issues"],
        "newly_judged": buckets["newly_judged"],
        "still_unknown": buckets["still_unknown"],
        "suspect_involved": buckets["suspect_involved"],
        "not_comparable": buckets["not_comparable"],
        "counts": {**counts, "resolution_rate": resolution_rate},
        "closure_metrics": {
            "resolution_rate": resolution_rate,
            "overdue_count": overdue_count,
            "newly_judged_rate": newly_judged_rate,
            "resolution_denominator": denominator,
            "newly_judged_denominator": before_cannot,
            "metrics_reliable": metrics_reliable,
        },
    }


# ─────────────────────────── Markdown 渲染 ───────────────────────────

def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def _item_lines(item: dict) -> list[str]:
    prefix = f"[{item['severity']}] " if item.get("severity") else ""
    head = f"- {prefix}`{item['rule_id']}` {item['title']}"
    meta = [f"{item['before_state']} → {item['after_state']}"]
    if item.get("region_before") or item.get("region_after"):
        meta.append(f"{item.get('region_before') or '—'} → {item.get('region_after') or '—'}")
    if item.get("deadline"):
        meta.append(f"期限 {item['deadline']}")
    if item.get("overdue"):
        meta.append(f"**逾期 {item['overdue_days']} 天**")
    return [head + "｜" + "｜".join(meta), f"    - {item['note']}"]


def render_markdown(cmp: dict) -> str:
    """把 compare() 的结果渲染成可演示、可留档的中文对照报告。"""
    before, after = cmp["before"], cmp["after"]
    counts, metrics = cmp["counts"], cmp["closure_metrics"]
    out: list[str] = [f"# 整改前后对照 · {cmp['store_id'] or '（未填门店编号）'}", ""]
    out += [f"> 前一次检查 `{before['inspection_id']}`（{before['submitted_at']}）"
            f" → 复拍 `{after['inspection_id']}`（{after['submitted_at']}）", ""]

    out += ["## 概览", "", "| 项 | 整改前 | 复拍后 |", "|---|---|---|"]
    out.append(f"| 检查编号 | `{before['inspection_id']}` | `{after['inspection_id']}` |")
    out.append(f"| 提交时间 | {before['submitted_at']} | {after['submitted_at']} |")
    out.append(f"| 结论 | {before['result']} | {after['result']} |")
    out.append(f"| 高/中/低 | {before['summary']['high']}/{before['summary']['medium']}"
               f"/{before['summary']['low']} | {after['summary']['high']}/{after['summary']['medium']}"
               f"/{after['summary']['low']} |")
    out.append(f"| 疑似 | {before['summary']['suspects']} | {after['summary']['suspects']} |")
    out.append(f"| 无法判断 | {before['summary']['cannot_judge']} | {after['summary']['cannot_judge']} |")
    out.append(f"| 证据充分度 | {_pct(before['evidence_sufficiency'])} | {_pct(after['evidence_sufficiency'])} |")
    out.append(f"| 机位 | {'、'.join(before['cameras']) or '—'} | {'、'.join(after['cameras']) or '—'} |")
    out.append(f"| provider | {before['provider']} | {after['provider']} |")
    out.append(f"| 规则库版本 | {before['rules_version']} | {after['rules_version']} |")
    out.append("")

    out += ["**闭环计数**", ""]
    reliable = bool(metrics.get("metrics_reliable"))
    flag = "" if reliable else "　**⚠ 不可作为结论**"
    out.append(f"- 已整改 `resolved` **{counts['resolved']}**｜未整改 `still_open` **{counts['still_open']}**"
               f"（其中逾期 **{metrics['overdue_count']}**）｜补拍后新可判 `newly_judged` "
               f"**{counts['newly_judged']}**｜新增问题 `new_issues` **{counts['new_issues']}**")
    out.append(f"- 仍判不了 `still_unknown` **{counts['still_unknown']}**｜疑似（未确认）"
               f"`suspect_involved` **{counts['suspect_involved']}**｜不可比 `not_comparable` "
               f"**{counts['not_comparable']}**")
    rate = counts["resolution_rate"]
    if rate is None:
        out.append(f"- **整改率 = resolved / (resolved + still_open) = 不计算**"
                   f"（分子 {counts['resolved']}，分母 {metrics['resolution_denominator']}）{flag}")
    else:
        out.append(f"- **整改率 = resolved / (resolved + still_open) = "
                   f"{counts['resolved']} / {metrics['resolution_denominator']} = {_pct(rate)}**{flag}")
    newly_rate = metrics["newly_judged_rate"]
    if metrics["newly_judged_denominator"]:
        if newly_rate is None:
            out.append(f"- **补拍后新可判率 = newly_judged / 前一轮 cannot_* = 不计算**"
                       f"（分子 {counts['newly_judged']}，分母 {metrics['newly_judged_denominator']}）{flag}")
        else:
            out.append(f"- **补拍后新可判率 = newly_judged / 前一轮 cannot_* = "
                       f"{counts['newly_judged']} / {metrics['newly_judged_denominator']} = "
                       f"{_pct(newly_rate)}**{flag}")
    else:
        out.append("- **补拍后新可判率 = newly_judged / 前一轮 cannot_* = 不计算**"
                   f"（前一轮没有判不了的项）{flag}")
    out.append(f"- 指标可靠性 `metrics_reliable` = **{'true' if reliable else 'false'}**"
               + ("" if reliable else "（门店 / 报告完备性 / 规则库版本校验未全部通过，两项率只能用于定位问题）"))
    out.append("")

    for warning in cmp["warnings"]:
        out.append(f"> **警告：{warning}**")
    if cmp["warnings"]:
        out.append("")

    for name, label in _SECTIONS:
        items = cmp[name]
        out += [f"## {label}（{name} = {len(items)}）", ""]
        if not items:
            out += ["（无）", ""]
            continue
        for item in items:
            out += _item_lines(item)
        out.append("")

    out += ["## 口径说明", "",
            "- **整改率 = resolved / (resolved + still_open)**：分子是复拍后问题消失的规则条数，"
            "分母是\"前一轮判为问题（finding）且本轮可对照\"的规则条数。"
            "分母**不含** suspect（疑似）/ not_comparable（机位不同）/ newly_judged（此前判不了）"
            "/ new_issues（本轮新增）。",
            "- **逾期**：`finding → finding` 时，用前一轮的 `suggested_deadline` 与复拍报告的 "
            "`submitted_at` 比日期；**期限当天不算逾期**，晚于期限即逾期，天数 = 复拍日 − 期限。",
            "- **补拍后新可判率 = newly_judged / 前一轮所有 cannot_\\*（cannot_retake + cannot_human）**："
            "衡量补拍把多少\"判不了\"变成\"可判\"。",
            "- **机位不可比不得宣布闭环**：本轮为 `resolved / newly_judged` 的规则，若两次报告的候选机位"
            "**没有交集**（或复拍完全没拍该规则的机位），一律降级 `not_comparable`——"
            "不许用别处的照片宣布\"已整改\"。坏消息（仍未整改 / 新增 / 仍判不了）不设此门槛。",
            "- **疑似不计分**：任一环节为 `suspect` 的规则归 `suspect_involved`，进不了整改率分母"
            "（督导确认前不算门店问题）。",
            "- **两轮都无问题**（如 `clear → clear`）的规则不进入任何清单：没有变化就没有对照项。",
            "- **不可比**除机位外，还包括\"规则不在当前规则库（版本不同）\"与\"判定表未覆盖的组合\"，"
            "理由写在每条 `note` 里；不可比项不进整改率分母。",
            "- 门店校验：`same_store = " + str(cmp["same_store"]).lower() + "`。"
            "跨门店（或门店编号缺失）时**两个率都为 `null`**（整改率与补拍后新可判率均不计算），不硬算。",
            "- **指标可靠性 `metrics_reliable`**：同时满足 ①同一门店 ②两份报告 `summary.total_rules` 等于"
            "当前规则库检查项数 ③两份报告 `rules_version` 等于当前规则库版本，才为 `true`。"
            "任一条不成立时，两项率仍照常列出（跨门店除外）但都标 **⚠ 不可作为结论**——"
            "因为 `resolved` 依赖\"后一轮没提到 = 判为无问题\"，报告被裁剪或版本不一致时会出现假闭环。",
            "- 本对照**只读**两次已落库的报告：不重新判图、不引入工单状态、不修改任何历史结论。",
            ""]
    return "\n".join(out).rstrip() + "\n"
