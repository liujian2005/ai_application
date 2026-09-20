"""报告产出：证据裁剪图 + 原图问题定位图 + 自包含单文件 HTML 报告。

- 绘图与落盘统一走 PIL：`cv2.putText` 画不了中文（会输出 `?`），`cv2.imwrite` 在 Windows
  上写不了中文路径。图像归一化与中文字体加载复用 `quality_gate` 的公共工具，避免两套 IO 实现。
- HTML 报告自包含（内联 CSS、不引 CDN，离线可打开），中文文案，可直接存档 / 打印 / 发门店。
- `provider == "mock"` 时页面顶部固定输出"演示模式"横幅（ADR-0005、F08 §4）。
- 渲染对字段缺失保持容错：证据图缺失只显示占位框，不抛异常、不白屏。
"""
from __future__ import annotations

import html
from enum import Enum
from pathlib import Path
from urllib.parse import quote

import cv2
from PIL import Image, ImageDraw

from .contract import Report
from .quality_gate import load_cjk_font, save_pil_image, to_bgr_array

EVIDENCE_MIN_WIDTH = 400                      # 证据裁剪图的最小宽度（px）
EVIDENCE_BORDER_RGB = (217, 48, 37)           # #d93025
SEVERITY_COLOR = {"高": "#d93025", "中": "#e8710a", "低": "#1a73e8"}
SEVERITY_COLOR_RGB = {"高": (217, 48, 37), "中": (232, 113, 10), "低": (26, 115, 232)}
SEVERITY_ORDER = {"高": 0, "中": 1, "低": 2}
RESULT_COLOR = {"合规": "#188038", "不合规": "#d93025", "无法判断": "#5f6368"}
QUALITY_TEXT = {"ok": "正常", "warn": "警告", "fail": "不达标"}
QUALITY_COLOR = {"ok": "#188038", "warn": "#e8900a", "fail": "#d93025"}
ACTION_TEXT = {"retake": "请补拍", "human": "需人工/现场确认"}
MOCK_BANNER_TEXT = "演示模式：未接入视觉模型，结论为占位"
UNKNOWN_COLOR = "#5f6368"


def _field(obj, name: str, default=None):
    """读取字段，容忍 pydantic 模型 / dict / 字段缺失；枚举统一取 `.value`。"""
    if isinstance(obj, dict):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    if isinstance(value, Enum):
        value = value.value
    return default if value is None else value


def _text(value, default: str = "") -> str:
    """转成可安全嵌进 HTML 的文本。"""
    if value is None or value == "":
        return html.escape(default)
    return html.escape(str(value))


def _bbox_xywh(bbox) -> tuple[int, int, int, int] | None:
    """契约坐标是 [x, y, w, h]（原图像素）；非法/缺失返回 None。"""
    if not bbox or len(bbox) < 4:
        return None
    try:
        x, y, w, h = (int(round(float(v))) for v in bbox[:4])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def save_evidence_crop(img, bbox, out_path, pad: int = 24) -> str:
    """裁剪证据图：按 `bbox` 外扩 `pad`、越界裁到图内，加红色边框。

    宽度不足 `EVIDENCE_MIN_WIDTH` 时按 2 倍双三次放大（仍不足则继续翻倍，最多 8 倍），
    保证小目标（价签、末端商品）在报告里看得清。返回写出路径。
    """
    bgr = to_bgr_array(img)
    height, width = bgr.shape[:2]
    box = _bbox_xywh(bbox)
    if box is None:
        crop = bgr.copy()                                   # 契约要求 finding 必带 bbox；缺失时降级为整图
    else:
        x, y, w, h = box
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
        crop = bgr[y0:y1, x0:x1].copy() if x1 > x0 and y1 > y0 else bgr.copy()

    crop_h, crop_w = crop.shape[:2]
    factor = 1
    while crop_w * factor < EVIDENCE_MIN_WIDTH and factor < 8:
        factor *= 2
    if factor > 1:
        crop = cv2.resize(crop, (crop_w * factor, crop_h * factor), interpolation=cv2.INTER_CUBIC)

    crop_h, crop_w = crop.shape[:2]
    border = max(4, min(12, min(crop_w, crop_h) // 60))
    cv2.rectangle(
        crop,
        (border // 2, border // 2),
        (crop_w - 1 - border // 2, crop_h - 1 - border // 2),
        EVIDENCE_BORDER_RGB[::-1],                          # RGB → BGR
        border,
    )
    return save_pil_image(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), out_path)


def save_original_with_boxes(img, findings, out_path) -> str:
    """在原图上画出所有 finding 的 bbox（高=红 / 中=橙 / 低=蓝）与中文序号角标。

    `findings` 按调用方过滤好的清单绘制（同一张照片的结论），支持 `Finding` 或 dict。
    序号对应 HTML 报告里的结论清单；缺少 bbox 的条目跳过。返回写出路径。
    """
    bgr = to_bgr_array(img)
    height, width = bgr.shape[:2]
    pil_image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    base_size = max(13, min(30, int(min(width, height) / 60)))
    font, has_cjk = load_cjk_font(None, base_size)
    legend_font, _ = load_cjk_font(None, max(12, int(base_size * 0.85)))

    drawn = 0
    for index, finding in enumerate(list(findings or []), start=1):
        box = _bbox_xywh(_field(finding, "bbox"))
        if box is None:
            continue
        x, y, w, h = box
        severity = _field(finding, "severity", "低")
        rgb = SEVERITY_COLOR_RGB.get(severity, (95, 99, 104))
        line = max(3, min(9, min(w, h) // 45))
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=rgb, width=line)

        label = f"问题{index}" if has_cjk else f"#{index}"
        lbox = draw.textbbox((0, 0), label, font=font)
        lw, lh = lbox[2] - lbox[0], lbox[3] - lbox[1]
        chip_h = lh + 8
        chip_y = y - chip_h - 2 if y - chip_h - 2 >= 0 else y + 2
        chip_x = min(x, max(0, width - lw - 12))
        draw.rectangle([chip_x, chip_y, chip_x + lw + 10, chip_y + chip_h], fill=rgb)
        draw.text((chip_x + 5, chip_y + 4 - lbox[1]), label, font=font, fill=(255, 255, 255))
        drawn += 1

    bar_h = max(30, int(base_size * 2.0))
    strip = Image.new("RGB", (width, bar_h), (33, 33, 33))
    strip_draw = ImageDraw.Draw(strip)
    legend_y = max(5, (bar_h - base_size) // 2)
    if has_cjk:
        caption = (
            f"共标注 {drawn} 处问题　高（红）/ 中（橙）/ 低（蓝）　序号与报告结论清单一一对应"
            if drawn
            else "本图未发现需要标注的问题"
        )
    else:
        caption = f"{drawn} issue(s) marked" if drawn else "no issue marked"
    strip_draw.text((max(8, int(base_size * 0.6)), legend_y), caption, font=legend_font, fill=(236, 236, 236))
    for index, severity in enumerate(("高", "中", "低")):
        chip_x = width - max(8, int(base_size * 0.6)) - (3 - index) * int(base_size * 2.6)
        strip_draw.rectangle(
            [chip_x, legend_y + 3, chip_x + int(base_size * 0.9), legend_y + base_size - 1],
            fill=SEVERITY_COLOR_RGB[severity],
        )

    canvas = Image.new("RGB", (width, height + bar_h), (255, 255, 255))
    canvas.paste(pil_image, (0, 0))
    canvas.paste(strip, (0, height))
    return save_pil_image(canvas, out_path)


def _media_url(media_prefix: str, url: str | None) -> str:
    """把证据/标注图映射成报告可用的地址：`{media_prefix}/{evidence_url 的文件名}`。"""
    if not url:
        return ""
    name = Path(str(url).replace("\\", "/")).name
    if not name:
        return ""
    prefix = str(media_prefix or "").rstrip("/")
    return f"{prefix}/{quote(name)}" if prefix else quote(name)


def _evidence_figure(media_prefix: str, url: str | None, caption: str) -> str:
    src = _media_url(media_prefix, url)
    if not src:
        return f'<div class="figure empty">证据图缺失</div>'
    return (
        f'<figure class="figure"><img src="{html.escape(src)}" alt="{html.escape(caption)}"'
        f' loading="lazy"><figcaption>{html.escape(caption)}</figcaption></figure>'
    )


def _meta_row(label: str, value: str) -> str:
    if not value:
        return ""
    return f'<div class="meta-row"><dt>{html.escape(label)}</dt><dd>{value}</dd></div>'


def _issue_card(media_prefix: str, item, index: int, suspect: bool) -> str:
    severity = _field(item, "severity", "低")
    color = SEVERITY_COLOR.get(severity, UNKNOWN_COLOR)
    requires_human = bool(_field(item, "requires_human", False))
    confidence = _field(item, "confidence")

    badges = [f'<span class="badge" style="background:{color}">{_text(severity, "低")}严重</span>']
    if suspect:
        badges.append('<span class="badge badge-suspect">待督导确认</span>')
    if requires_human:
        badges.append('<span class="badge badge-human">需人工确认</span>')

    meta = "".join(
        [
            _meta_row(
                "对应标准",
                f'{_text(_field(item, "standard"))}'
                f'<span class="rule-id">{_text(_field(item, "rule_id"))}</span>',
            ),
            _meta_row("标准溯源", _text(_field(item, "source"))),
            _meta_row(
                "问题区域",
                f'{_text(_field(item, "camera"), "未指定机位")} · {_text(_field(item, "region"), "未标注区域")}'
                f'（照片 {_text(_field(item, "photo_id"), "未标注")}）',
            ),
            _meta_row("整改建议", _text(_field(item, "remediation"))),
            _meta_row("建议期限", _text(_field(item, "suggested_deadline"))),
            _meta_row(
                "判定方式",
                f'{_text(_field(item, "method"), "未标注")}'
                + (f'　置信度 {round(float(confidence) * 100)}%' if isinstance(confidence, (int, float)) else ""),
            ),
        ]
    )
    return (
        f'<article class="card issue{" suspect" if suspect else ""}">'
        f'<header class="issue-head"><span class="idx">{index}</span>'
        f'<span class="issue-title">{_text(_field(item, "title"), "未命名检查项")}</span>'
        f'<span class="badges">{"".join(badges)}</span></header>'
        f'<p class="issue-kicker">{_text(_field(item, "category"))}</p>'
        f'<p class="issue-text">{_text(_field(item, "issue"), "未填写问题描述")}</p>'
        f'<div class="issue-body">{_evidence_figure(media_prefix, _field(item, "evidence_url"), "证据裁剪图")}'
        f'<dl class="meta">{meta}</dl></div>'
        f"</article>"
    )


def _cannot_judge_card(items: list) -> str:
    groups = {"retake": [], "human": []}
    for item in items:
        action = _field(item, "action", "human")
        groups["retake" if action == "retake" else "human"].append(item)

    blocks = []
    for key in ("retake", "human"):
        rows = groups[key]
        heading = "请补拍（照片质量或机位缺失导致，T1）" if key == "retake" else "需人工或现场确认（照片承载不了的信息，T2）"
        if not rows:
            blocks.append(f'<h4 class="cj-group">{heading}</h4><p class="muted">无</p>')
            continue
        body = []
        for item in rows:
            where = " · ".join(
                part
                for part in (
                    _field(item, "camera"),
                    f'照片 {_field(item, "photo_id")}' if _field(item, "photo_id") else "",
                )
                if part
            )
            body.append(
                '<li class="cj-item">'
                f'<div class="cj-head"><span class="rule-id">{_text(_field(item, "rule_id"))}</span>'
                f'<span class="cj-title">{_text(_field(item, "title"), "未命名检查项")}</span>'
                f'<span class="badge badge-t">{_text(_field(item, "reason_type"), "T1")}</span>'
                f'<span class="badge badge-action">{ACTION_TEXT[key]}</span></div>'
                f'<p class="cj-reason">{_text(_field(item, "reason"), "未填写原因")}</p>'
                + (f'<p class="muted">{_text(where)}</p>' if where else "")
                + "</li>"
            )
        blocks.append(f'<h4 class="cj-group">{heading}</h4><ul class="cj-list">{"".join(body)}</ul>')

    return (
        '<section class="card neutral"><h2>无法判断</h2>'
        f'<p class="muted">共 {len(items)} 项。"无法判断"不等于"不合格"：系统明确拒绝给结论，'
        "请按下表补拍或转人工，不得计入门店不合规。</p>"
        f'{"".join(blocks)}</section>'
    )


def _photo_card(media_prefix: str, photo) -> str:
    quality = _field(photo, "quality", {}) or {}
    status = _field(quality, "status", "")
    annotated = _field(quality, "annotated_url")
    tiles = list(_field(quality, "tiles", []) or [])
    bad_tiles = [t for t in tiles if _field(t, "status") in ("warn", "fail")]
    duplicate_of = _field(photo, "duplicate_of")

    tile_chips = "".join(
        f'<li class="tile-chip" style="border-color:{QUALITY_COLOR.get(_field(t, "status"), UNKNOWN_COLOR)}">'
        f'<span class="tile-region">{_text(_field(t, "region"), "未标注区域")}</span>'
        f'<span class="tile-status" style="color:{QUALITY_COLOR.get(_field(t, "status"), UNKNOWN_COLOR)}">'
        f'{_text(QUALITY_TEXT.get(_field(t, "status"), "未标注"))}</span>'
        f'<span class="tile-reason">{_text("、".join(_field(t, "reasons", []) or []))}</span></li>'
        for t in bad_tiles
    )

    size = _field(photo, "size", []) or []
    size_text = f"{size[0]}×{size[1]}" if len(size) >= 2 else "尺寸未知"
    notes = []
    if duplicate_of:
        notes.append('<p class="note warn">与同批次其它照片重复（疑似重复提交），该照片的结论可信度下降。</p>')
    if status == "fail":
        notes.append('<p class="note fail">该照片质量不达标，依赖它的检查项会被列入「无法判断」，建议补拍后重交。</p>')
    elif status == "warn":
        notes.append('<p class="note warn">该照片存在质量警告区域，落在这些区域的检查项可能转为「无法判断」。</p>')

    return (
        '<article class="card photo">'
        '<header class="photo-head">'
        f'<span class="badge" style="background:{QUALITY_COLOR.get(status, UNKNOWN_COLOR)}">'
        f'{_text(QUALITY_TEXT.get(status, "质量未标注"))}</span>'
        f'<span class="photo-title">{_text(_field(photo, "filename"), "未命名照片")}</span>'
        f'<span class="muted">机位：{_text(_field(photo, "camera"), "未指定")} · {html.escape(size_text)} · '
        f'正常 {_field(quality, "ok", "—")} / 警告 {_field(quality, "warn", "—")} / 不达标 {_field(quality, "fail", "—")}'
        "</span></header>"
        + "".join(notes)
        + (f'<ul class="tile-list">{tile_chips}</ul>' if tile_chips else "")
        + _evidence_figure(media_prefix, annotated, "区域质量标注图")
        + "</article>"
    )


def render_html_report(report: Report, media_prefix: str, out_path) -> str:
    """渲染自包含单文件 HTML 报告（内联 CSS、无 CDN），返回写出路径。

    `media_prefix` 是媒体访问前缀（如 `/media/insp_xxx`），配合 `evidence_url` /
    `annotated_url` 的文件名拼成图片地址（见《接口契约总表》§1 的 `/media/...`）。
    """
    result = _field(report, "result", "")
    result_color = RESULT_COLOR.get(result, UNKNOWN_COLOR)
    summary = _field(report, "summary", {}) or {}
    sufficiency = _field(report, "evidence_sufficiency")
    sufficiency_text = f"{round(float(sufficiency) * 100)}%" if isinstance(sufficiency, (int, float)) else "未计算"
    provider = _field(report, "provider", "")
    is_mock = provider == "mock"

    findings = sorted(
        list(_field(report, "findings", []) or []), key=lambda f: SEVERITY_ORDER.get(_field(f, "severity"), 9)
    )
    suspects = sorted(
        list(_field(report, "suspects", []) or []), key=lambda f: SEVERITY_ORDER.get(_field(f, "severity"), 9)
    )
    cannot_judge = list(_field(report, "cannot_judge", []) or [])
    photos = list(_field(report, "photos", []) or [])

    counters = [
        ("高", _field(summary, "high", 0), SEVERITY_COLOR["高"]),
        ("中", _field(summary, "medium", 0), SEVERITY_COLOR["中"]),
        ("低", _field(summary, "low", 0), SEVERITY_COLOR["低"]),
        ("疑似", _field(summary, "suspects", 0), UNKNOWN_COLOR),
        ("无法判断", _field(summary, "cannot_judge", 0), UNKNOWN_COLOR),
    ]
    counter_html = "".join(
        f'<div class="counter"><span class="counter-value" style="color:{color}">{value}</span>'
        f'<span class="counter-label">{label}</span></div>'
        for label, value, color in counters
    )

    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>陈列检查报告 · {_text(_field(report, "store_name") or _field(report, "store_id"), "门店")}</title>',
        f"<style>{_CSS}</style></head><body>",
    ]

    if is_mock:
        parts.append(
            f'<div class="mock-banner"><strong>{html.escape(MOCK_BANNER_TEXT)}</strong>'
            f'<span>本报告由离线占位判定（provider={html.escape(str(provider))}）生成，'
            "不代表真实模型识别能力，不得作为奖惩依据。</span></div>"
        )

    parts.append(
        '<main class="page">'
        '<header class="report-head">'
        '<h1>门店陈列检查报告</h1>'
        f'<p class="head-store">{_text(_field(report, "store_name"), "未填写门店名")}'
        f'<span class="muted">（{_text(_field(report, "store_id"), "未填写门店编号")}）</span></p>'
        '<p class="head-sub muted">'
        f'检查编号 {_text(_field(report, "inspection_id"))} · 提交时间 {_text(_field(report, "submitted_at"))} · '
        f'判定提供方 {html.escape(str(provider or "未标注"))}'
        f'{"（演示模式）" if is_mock else ""}'
        "</p></header>"
    )

    parts.append(
        f'<section class="card verdict" style="border-color:{result_color}">'
        f'<div class="verdict-main"><span class="verdict-result" style="color:{result_color}">'
        f'{_text(result, "未判定")}</span>'
        f'<p class="verdict-reason">{_text(_field(report, "result_reason"), "未填写结论理由")}</p></div>'
        '<div class="verdict-side">'
        f'<div class="metric"><span class="metric-value">{html.escape(sufficiency_text)}</span>'
        '<span class="metric-label">证据充分度</span></div>'
        f'<div class="metric"><span class="metric-value">{_field(summary, "judged_rules", "—")}'
        f'/{_field(summary, "total_rules", "—")}</span>'
        '<span class="metric-label">可判规则</span></div>'
        "</div></section>"
        f'<section class="counters">{counter_html}</section>'
    )

    parts.append(f'<section class="section"><h2>问题清单（{len(findings)}）</h2>')
    if findings:
        parts.extend(_issue_card(media_prefix, item, i, False) for i, item in enumerate(findings, start=1))
    else:
        parts.append('<p class="card empty-text">未检出需要门店整改的问题（问题按严重度排序，高→中→低）。</p>')
    parts.append("</section>")

    parts.append(f'<section class="section"><h2>疑似问题（{len(suspects)}）</h2>')
    parts.append('<p class="muted">低置信度命中，进入督导复核队列，<strong>不参与门店计分</strong>。</p>')
    if suspects:
        parts.extend(_issue_card(media_prefix, item, i, True) for i, item in enumerate(suspects, start=1))
    else:
        parts.append('<p class="card empty-text">无疑似问题。</p>')
    parts.append("</section>")

    parts.append(_cannot_judge_card(cannot_judge))

    parts.append(f'<section class="section"><h2>照片质量（{len(photos)} 张）</h2>')
    if photos:
        parts.extend(_photo_card(media_prefix, photo) for photo in photos)
    else:
        parts.append('<p class="card empty-text">无照片信息。</p>')
    parts.append("</section>")

    parts.append(
        '<footer class="card footer">'
        '<h2>留痕与免责</h2><dl class="meta">'
        + _meta_row("检查编号", _text(_field(report, "inspection_id")))
        + _meta_row("门店", f'{_text(_field(report, "store_name"), "—")}（{_text(_field(report, "store_id"), "—")}）')
        + _meta_row("提交时间", _text(_field(report, "submitted_at")))
        + _meta_row("判定提供方", f'{_text(provider, "—")}　模型 {_text(_field(report, "model"), "未指定")}')
        + _meta_row("规则版本", _text(_field(report, "rules_version"), "—"))
        + _meta_row("引擎版本", _text(_field(report, "engine_version"), "—"))
        + "</dl>"
        f'<p class="disclaimer">{_text(_field(report, "disclaimer"), "本结论由 AI 辅助生成，不直接作为奖惩依据。")}</p>'
        "</footer></main></body></html>"
    )

    path = Path(out_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return str(path)


_CSS = """
:root{--unknown:#5f6368; --ink:#202124; --line:#e3e6ea; --bg:#f5f6f8; --card:#fff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei","PingFang SC","Hiragino Sans GB",sans-serif;
  font-size:15px;line-height:1.65}
h1{font-size:21px;margin:0 0 4px}
h2{font-size:17px;margin:0 0 10px}
h3,h4{font-size:15px;margin:14px 0 6px}
p{margin:6px 0}
.muted{color:var(--unknown);font-size:13px}
.page{max-width:920px;margin:0 auto;padding:18px 14px 48px}
.mock-banner{background:#fff8e1;border-bottom:1px solid #f0d48a;border-left:6px solid #f2b300;
  color:#7a5b00;padding:10px 16px;font-size:13px;display:flex;flex-direction:column;gap:2px}
.report-head{margin:4px 0 14px}
.head-store{font-size:15px;font-weight:600;margin:0}
.head-sub{margin:2px 0 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:0 0 12px;
  box-shadow:0 1px 2px rgba(60,64,67,.06)}
.verdict{display:flex;flex-wrap:wrap;gap:12px;justify-content:space-between;border-left-width:6px}
.verdict-main{flex:1 1 320px;min-width:260px}
.verdict-result{font-size:26px;font-weight:700;letter-spacing:2px}
.verdict-reason{margin:6px 0 0}
.verdict-side{display:flex;gap:24px;align-items:center}
.metric{text-align:center;min-width:88px}
.metric-value{display:block;font-size:20px;font-weight:700}
.metric-label{display:block;font-size:12px;color:var(--unknown)}
.counters{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 16px}
.counter{flex:1 1 96px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 10px;text-align:center}
.counter-value{display:block;font-size:20px;font-weight:700}
.counter-label{display:block;font-size:12px;color:var(--unknown)}
.section{margin:22px 0 0}
.section>h2{border-left:4px solid var(--line);padding-left:8px}
.badges{display:flex;gap:6px;flex-wrap:wrap;margin-left:auto}
.badge{color:#fff;border-radius:999px;padding:1px 9px;font-size:12px;white-space:nowrap}
.badge-suspect{background:var(--unknown)}
.badge-human{background:#b3261e}
.badge-t{background:var(--unknown)}
.badge-action{background:var(--low)}
.issue-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.issue-title{font-weight:600}
.idx{display:inline-flex;align-items:center;justify-content:center;min-width:22px;height:22px;border-radius:50%;
  background:var(--ink);color:#fff;font-size:12px}
.issue-kicker{color:var(--unknown);font-size:12px;margin:6px 0 0}
.issue-text{margin:4px 0 10px}
.issue.suspect{border-style:dashed;border-width:2px;background:#fcfcfd}
.issue-body{display:grid;grid-template-columns:minmax(180px,260px) 1fr;gap:14px;align-items:start}
.figure{margin:0}
.figure img{width:100%;height:auto;border-radius:8px;border:1px solid var(--line);display:block}
.figure figcaption{font-size:12px;color:var(--unknown);margin-top:4px}
.figure.empty{border:1px dashed var(--line);border-radius:8px;padding:22px 10px;text-align:center;color:var(--unknown);font-size:12px}
.meta{margin:0}
.meta-row{display:flex;gap:8px;padding:3px 0;border-bottom:1px dashed #eef0f2;font-size:13.5px}
.meta-row:last-child{border-bottom:0}
.meta-row dt{flex:0 0 72px;color:var(--unknown);margin:0}
.meta-row dd{margin:0;flex:1}
.rule-id{display:inline-block;margin-left:6px;font-family:ui-monospace,Consolas,monospace;font-size:12px;
  color:var(--unknown);background:#f1f3f4;border-radius:4px;padding:0 5px}
.neutral{background:#fafafa;border-color:#dadce0}
.cj-group{margin:14px 0 4px;color:var(--unknown)}
.cj-list{list-style:none;margin:0;padding:0}
.cj-item{border-top:1px dashed #e3e6ea;padding:8px 0}
.cj-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.cj-title{font-weight:600}
.cj-reason{margin:4px 0 0;font-size:13.5px}
.empty-text{color:var(--unknown)}
.note{margin:6px 0;font-size:13px;border-radius:8px;padding:6px 10px}
.note.warn{background:#fff8e1;color:#7a5b00}
.note.fail{background:#fce8e6;color:#a50e0e}
.tile-list{list-style:none;display:flex;flex-wrap:wrap;gap:6px;padding:0;margin:8px 0}
.tile-chip{border:1px solid var(--line);border-left-width:4px;border-radius:6px;padding:2px 8px;font-size:12px;
  display:flex;gap:6px;background:#fff}
.tile-region{font-weight:600}
.tile-reason{color:var(--unknown)}
.photo-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.photo-title{font-weight:600}
.footer{margin-top:22px}
.disclaimer{margin-top:10px;padding-top:8px;border-top:1px dashed #e3e6ea;color:var(--unknown);font-size:12.5px}
@media (max-width:640px){
  .issue-body{grid-template-columns:1fr}
  .verdict-side{width:100%;justify-content:space-around}
  .meta-row{flex-direction:column;gap:0}
  .meta-row dt{flex:none}
}
@media print{
  body{background:#fff}
  .card{break-inside:avoid;box-shadow:none}
}
""".strip()
