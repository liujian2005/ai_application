#!/usr/bin/env python
"""评测 harness：把检查报告与人工标注对照，输出分项混淆矩阵与“无法判断”占比。

用法：
    python -m agent.cli --photos .research/store*.jpg --camera 全景 --store-id EVAL-1
    python eval/run_eval.py --pred-dir data/inspections

设计说明：
- 预测以 `photos[].filename` 与 labels 的 `photo` 关联（文件名须能对上）。
- 标注取值：hit / clear / cannot / suspect_or_cannot / human。
- 这不是准确率报表：种子集只有 4 张真实照片，**不具备统计意义**，用于跑通 harness 与回归。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
LABELS = Path(__file__).resolve().parent / "labels.json"
OUT = Path(__file__).resolve().parent / "last_result.json"

POSITIVE = {"hit", "suspect_or_cannot"}


def load_labels(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def predicted_state(report: dict, rule_id: str) -> str:
    """把报告里该规则的状态归一成一个词。"""
    for finding in report.get("findings") or []:
        if finding.get("rule_id") == rule_id:
            return "hit"
    for suspect in report.get("suspects") or []:
        if suspect.get("rule_id") == rule_id:
            return "suspect"
    for entry in report.get("cannot_judge") or []:
        if entry.get("rule_id") == rule_id:
            return "human" if entry.get("action") == "human" else "cannot"
    return "clear"


def match(expected: str, actual: str) -> bool:
    if expected == "suspect_or_cannot":
        return actual in {"suspect", "cannot", "human", "hit"}
    if expected == "hit":
        return actual in {"hit", "suspect"}
    if expected == "cannot":
        # “无法判断”包含两种动作：补拍（照片问题）与人工（照片判不了）——都算说清了"不知道"
        return actual in {"cannot", "human"}
    return expected == actual


def demo_limited(report: dict, rule_id: str) -> bool:
    """演示模式（mock）下，占位模型不具备能力的条目不应计入一致性统计。

    否则会把"当前没有接入视觉模型"误算成"系统判断错了"，污染评测口径。
    """
    for entry in report.get("cannot_judge") or []:
        if entry.get("rule_id") == rule_id and "演示模式" in (entry.get("reason") or ""):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="检查结果与标注对照")
    parser.add_argument("--pred-dir", default=str(PROJECT / "data" / "inspections"))
    parser.add_argument("--labels", default=str(LABELS))
    args = parser.parse_args()

    labels = load_labels(Path(args.labels))
    reports = []
    for path in sorted(Path(args.pred_dir).glob("*.json")):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            print(f"[WARN] 跳过无法解析的报告：{path.name}")

    if not reports:
        print(f"[FAIL] {args.pred_dir} 下没有可用的报告 JSON。先跑一次检查（见 eval/README.md）。")
        return 1

    # 每张照片取"最新一份"报告，避免历史报告污染统计口径
    def _ts(report: dict) -> str:
        return str(report.get("submitted_at", ""))

    by_photo: dict[str, dict] = {}
    for report in reports:
        for photo in report.get("photos") or []:
            name = photo.get("filename", "")
            current = by_photo.get(name)
            if current is None or _ts(report) >= _ts(current):
                by_photo[name] = report
    used = []
    for report in by_photo.values():
        if all(report is not item for item in used):
            used.append(report)
    ignored = len(reports) - len(used)
    if ignored > 0:
        print(f"[说明] 目录里共 {len(reports)} 份报告，统计只使用每张照片的最新一份"
              f"（忽略历史 {ignored} 份；需要全量对比请先清理 data/inspections）")

    print(f"=== 评测（报告 {len(reports)} 份，标注用例 {len(labels['cases'])} 个）===")
    print(f"种子集说明：{labels['meta'].get('note', '')}\n")

    print(f"{'照片':<18}{'规则':<10}{'预期':<18}{'实际':<10}结果")
    print("-" * 66)
    agree = total = skipped = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    missing_photos = []
    for case in labels["cases"]:
        report = by_photo.get(case["photo"])
        if report is None:
            missing_photos.append(case["photo"])
            continue
        for rule_id, expected in case.get("expect", {}).items():
            actual = predicted_state(report, rule_id)
            if demo_limited(report, rule_id):
                skipped += 1
                print(f"{case['photo']:<18}{rule_id:<10}{expected:<18}{actual:<10}"
                      f"跳过（演示模式：占位模型不具该能力）")
                continue
            hit = match(expected, actual)
            agree += int(hit)
            total += 1
            confusion[rule_id][f"预期={expected}/实际={actual}"] += 1
            print(f"{case['photo']:<18}{rule_id:<10}{expected:<18}{actual:<10}{'一致' if hit else '不一致'}")
    print("-" * 66)
    rate = (agree / total) if total else 0.0
    print(f"一致性：{agree}/{total} = {rate:.0%}" + (f"（另有 {skipped} 项因演示模式无法评测）" if skipped else ""))

    if missing_photos:
        print(f"\n[注意] 以下照片在报告里找不到（请确认文件名与提交时一致）：{sorted(set(missing_photos))}")

    # 全局指标（只用每张照片的最新报告）
    sufficiencies = [r.get("evidence_sufficiency", 0.0) for r in used]
    cannot_ratios, rule_states = [], defaultdict(lambda: defaultdict(int))
    for report in used:
        total_rules = (report.get("summary") or {}).get("total_rules") or 0
        cannot = len(report.get("cannot_judge") or [])
        if total_rules:
            cannot_ratios.append(cannot / total_rules)
        for rule_id in list({f["rule_id"] for f in report.get("findings") or []}
                            | {s["rule_id"] for s in report.get("suspects") or []}
                            | {c["rule_id"] for c in report.get("cannot_judge") or []}):
            rule_states[rule_id][predicted_state(report, rule_id)] += 1

    print(f"\n证据充分度：均值 {sum(sufficiencies) / len(sufficiencies):.0%}，"
          f"最低 {min(sufficiencies):.0%}，最高 {max(sufficiencies):.0%}")
    if cannot_ratios:
        print(f"“无法判断”占比：均值 {sum(cannot_ratios) / len(cannot_ratios):.0%}"
              f"（分母为总检查项数；演示模式下含模型能力受限项）")

    print("\n分项分布（规则 → 状态计数）：")
    for rule_id in sorted(rule_states):
        states = "，".join(f"{k}×{v}" for k, v in sorted(rule_states[rule_id].items()))
        print(f"  {rule_id:<10}{states}")

    result = {
        "reports": len(reports),
        "cases": len(labels["cases"]),
        "agreement": {"agree": agree, "total": total, "rate": round(rate, 4)},
        "evidence_sufficiency": {
            "mean": round(sum(sufficiencies) / len(sufficiencies), 4),
            "min": min(sufficiencies), "max": max(sufficiencies)},
        "cannot_judge_ratio": round(sum(cannot_ratios) / len(cannot_ratios), 4) if cannot_ratios else None,
        "rule_states": {k: dict(v) for k, v in rule_states.items()},
        "missing_photos": sorted(set(missing_photos)),
        "note": "种子集 n=4，仅用于跑通 harness 与回归，不代表真实准确率",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
