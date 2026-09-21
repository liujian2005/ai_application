"""命令行入口：无浏览器也能跑通全链路（验收与演示用）。

    python -m agent.cli --photos .research/store1.jpg --camera 挂装正面 --store-id SH-0123
    python -m agent.cli --check-rules
    python -m agent.cli --serve --port 8000
    python -m agent.cli --compare <前一次 inspection_id> [--after <复拍 inspection_id>] [--out 对照.md]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime
from pathlib import Path

from .compare import compare, render_markdown
from .config import get_settings
from .pipeline import (
    PipelineError,
    encode_image,
    inspect_batch,
    list_inspections,
    load_inspection,
)


def _expand(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        matched = sorted(glob.glob(pattern))
        if not matched:
            matched = [pattern]
        for item in matched:
            path = Path(item)
            if path.is_file():
                files.append(path)
    return files


def _camera_map(raw: str | None, files: list[Path]) -> dict[str, str]:
    """支持 --camera 全景（全部套用）或 --camera store1.jpg=挂装正面 store2.jpg=全景。"""
    if not raw:
        return {}
    if "=" not in raw:
        return {str(p): raw for p in files}
    mapping: dict[str, str] = {}
    for chunk in raw.split():
        name, _, camera = chunk.partition("=")
        if name and camera:
            mapping[name] = camera
    return mapping


def _timestamp(text: str | None) -> datetime:
    try:
        return datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return datetime.min


def _pick_after(before, cfg) -> str:
    """自动挑复拍：同门店、提交时间晚于 before 的**最近一次**；找不到就列出该门店现有记录。"""
    rows = list_inspections(limit=1000, cfg=cfg)
    store = (before.store_id or "").strip()
    same_store = [row for row in rows if (row.get("store_id") or "").strip() == store]
    later = [row for row in same_store
             if _timestamp(row.get("submitted_at")) > _timestamp(before.submitted_at)]
    if not later:
        listed = "\n".join(
            f"    - {row.get('inspection_id')}  {row.get('submitted_at', '')}  {row.get('result', '')}"
            for row in same_store
        ) or "    （该门店暂无其他记录）"
        raise PipelineError(
            "NOT_FOUND",
            f"门店 {store or '（未填编号）'} 没有晚于 {before.inspection_id}"
            f"（{before.submitted_at}）的复拍记录，请用 --after 指定。该门店现有记录：\n{listed}")
    later.sort(key=lambda row: _timestamp(row.get("submitted_at")))
    return later[0]["inspection_id"]


def _print_summary(report) -> None:
    summary = report.summary
    banner = "  [演示模式：未接入视觉模型，结论为占位]" if report.provider == "mock" else ""
    print(f"\n检查编号：{report.inspection_id}{banner}")
    print(f"门店：{report.store_id} {report.store_name}".rstrip())
    print(f"结论：{report.result.value} —— {report.result_reason}")
    print(f"证据充分度：{report.evidence_sufficiency:.0%}    provider={report.provider} "
          f"model={report.model or '-'}   规则库 v{report.rules_version}")

    print(f"\n问题清单（{len(report.findings)}）：高 {summary.high} / 中 {summary.medium} / 低 {summary.low}")
    order = {"高": 0, "中": 1, "低": 2}
    for finding in sorted(report.findings, key=lambda f: order.get(f.severity.value, 9))[:5]:
        flag = " [需人工确认]" if finding.requires_human else ""
        print(f"  - [{finding.severity.value}] {finding.rule_id} {finding.title}｜{finding.region}{flag}")
        print(f"      {finding.issue}")
        print(f"      依据：{finding.standard}（{finding.source}）")
        print(f"      整改：{finding.remediation}（建议 {finding.suggested_deadline} 前）")
    if len(report.findings) > 5:
        print(f"  …… 其余 {len(report.findings) - 5} 条见报告 JSON/HTML")

    if report.suspects:
        print(f"\n疑似（{len(report.suspects)}，待督导确认，不计门店问题）：")
        for suspect in report.suspects[:5]:
            print(f"  - {suspect.rule_id} {suspect.title}（置信度 {suspect.confidence}）{suspect.issue}")
        if len(report.suspects) > 5:
            print(f"  …… 其余 {len(report.suspects) - 5} 条见报告")

    if report.cannot_judge:
        retake = [c for c in report.cannot_judge if c.action.value == "retake"]
        human = [c for c in report.cannot_judge if c.action.value == "human"]
        print(f"\n无法判断（{len(report.cannot_judge)}）：需补拍 {len(retake)} / 需人工 {len(human)}")
        for item in retake[:4]:
            print(f"  - [补拍] {item.rule_id} {item.title}：{item.reason}")
        for item in human[:4]:
            print(f"  - [人工] {item.rule_id} {item.title}：{item.reason}")
        if len(report.cannot_judge) > 8:
            print(f"  …… 其余 {len(report.cannot_judge) - 8} 条见报告")
    print()


def _print_submission_notice(report, cfg) -> None:
    """提交元信息提示（F11）：幂等复用 / 疑似复用旧图或跨店照片。"""
    if report.duplicate_of:
        print(f"[幂等] 本次提交与 {report.duplicate_of}（{report.submitted_at}）内容完全相同，"
              f"已复用该记录，未重复消耗模型调用")
        return
    if not report.photo_reuse_of:
        return

    earlier = None
    try:
        earlier = load_inspection(report.photo_reuse_of, cfg=cfg)
    except PipelineError:
        pass
    if earlier is None:
        print(f"[警告] 疑似复用照片：与更早记录 {report.photo_reuse_of} 的照片完全相同，"
              f"请督导核实是否为新拍摄")
    elif (earlier.store_id or "").strip() == (report.store_id or "").strip():
        print(f"[警告] 疑似复用旧图：与 {report.photo_reuse_of}（{earlier.submitted_at}）照片完全相同，"
              f"已超出 {cfg.idempotency_window_minutes:g} 分钟幂等窗口；请督导核实是否为新拍摄")
    else:
        label = (earlier.store_id or "").strip() or "（未填编号）"
        print(f"[警告] 疑似跨店复用照片：与门店 {label} 的 {report.photo_reuse_of}"
              f"（{earlier.submitted_at}）照片完全相同；请督导核实")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent.cli", description="服装门店陈列检查助手（CLI）")
    parser.add_argument("--photos", nargs="*", default=[], help="照片路径，可多个，支持通配")
    parser.add_argument("--camera", default=None,
                        help="机位：单个值套用全部；或用 '文件名=机位' 逐个指定（空格分隔）")
    parser.add_argument("--store-id", default="", help="门店编号")
    parser.add_argument("--store-name", default="", help="门店名称")
    parser.add_argument("--json", action="store_true", help="stdout 打印完整报告 JSON")
    parser.add_argument("--list", action="store_true", help="列出历史检查记录")
    parser.add_argument("--show", default=None, help="显示某次检查记录（inspection_id）")
    parser.add_argument("--compare", default=None, metavar="BEFORE_ID",
                        help="整改前后对照：前一次检查的 inspection_id")
    parser.add_argument("--after", default=None, metavar="AFTER_ID",
                        help="对照用复拍报告的 inspection_id；缺省自动选同门店最近一次复拍")
    parser.add_argument("--out", default=None, metavar="PATH.md",
                        help="把对照报告同时写入该 Markdown 文件（默认只打到 stdout）")
    parser.add_argument("--check-rules", action="store_true", help="校验规则库")
    parser.add_argument("--serve", action="store_true", help="启动 HTTP 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = get_settings()

    if args.check_rules:
        from .rules import _main as rules_main

        return rules_main(["--check"])

    if args.serve:
        import uvicorn

        uvicorn.run("agent.server:app", host=args.host, port=args.port, log_level="info")
        return 0

    try:
        if args.list:
            rows = list_inspections(limit=20, cfg=cfg)
            if not rows:
                print("暂无检查记录")
                return 0
            print(f"{'检查编号':<28}{'门店':<14}{'结论':<8}{'高':<4}{'中':<4}{'低':<4}{'无法判断':<8}提交时间")
            for row in rows:
                summary = row.get("summary") or {}
                print(f"{row['inspection_id']:<28}{row.get('store_id', ''):<14}{row.get('result', ''):<8}"
                      f"{summary.get('high', 0):<4}{summary.get('medium', 0):<4}{summary.get('low', 0):<4}"
                      f"{summary.get('cannot_judge', 0):<8}{row.get('submitted_at', '')}")
            return 0

        if args.show:
            report = load_inspection(args.show, cfg=cfg)
            print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
                  if args.json else "")
            if not args.json:
                _print_summary(report)
                _print_submission_notice(report, cfg)
            return 0

        if args.compare:
            before = load_inspection(args.compare, cfg=cfg)
            after_id = args.after or _pick_after(before, cfg)
            markdown = render_markdown(compare(before, load_inspection(after_id, cfg=cfg)))
            print(markdown)
            if args.out:
                Path(args.out).write_text(markdown, encoding="utf-8")
                print(f"[OK] 对照报告已写入 {args.out}", file=sys.stderr)
            return 0

        if not args.photos:
            build_parser().print_help()
            return 2

        files = _expand(args.photos)
        if not files:
            print("[FAIL] 没有匹配到任何照片文件", file=sys.stderr)
            return 2
        cameras = _camera_map(args.camera, files)
        payload = [
            (path.name, cameras.get(str(path), cameras.get(path.name) or "未指定"),
             encode_image(path))
            for path in files
        ]
        outcome = inspect_batch(payload, store_id=args.store_id, store_name=args.store_name, cfg=cfg)
        if args.json:
            print(outcome.report.model_dump_json(indent=2))
        else:
            _print_summary(outcome.report)
            _print_submission_notice(outcome.report, cfg)
            for name, path in (outcome.artifacts or {}).items():
                print(f"{name}: {path}")
        return 0

    except PipelineError as exc:
        print(f"[FAIL] {exc.code}: {exc.message}" + (f" （字段 {exc.field}）" if exc.field else ""),
              file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
