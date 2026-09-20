"""端到端编排：字节 → 图片 → 判定 → 落库 → 产物。

对外只有三个入口：inspect_batch / list_inspections / load_inspection。
所有校验错误以 PipelineError(code, message, field) 抛出，便于 server 映射成契约错误体。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import report as report_mod
from .config import Settings, get_settings
from .contract import Report, new_inspection_id
from .engine import inspect
from .rules import RuleLibError, RuleSet, load_rules

log = logging.getLogger(__name__)


class PipelineError(Exception):
    """带错误码的业务异常，映射到契约 §3 的 detail.code。"""

    def __init__(self, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field

    def as_detail(self) -> dict:
        detail = {"code": self.code, "message": self.message}
        if self.field:
            detail["field"] = self.field
        return detail


@dataclass
class InspectionOutcome:
    report: Report
    artifacts: dict[str, str] = field(default_factory=dict)


def imdecode(data: bytes) -> np.ndarray:
    if not data:
        raise PipelineError("INVALID_IMAGE", "图片内容为空")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise PipelineError("INVALID_IMAGE", "图片解析失败（不是有效的 JPG/PNG）")
    return img


def encode_image(path: str | Path) -> bytes:
    return Path(path).read_bytes()


def _ruleset(cfg: Settings) -> RuleSet:
    try:
        return load_rules(cfg.rules_path)
    except RuleLibError as exc:
        raise PipelineError("RULE_LIB_INVALID", str(exc)) from exc


def inspect_batch(files: list[tuple[str, str, bytes]], store_id: str, store_name: str = "",
                  cfg: Settings | None = None, persist: bool = True) -> InspectionOutcome:
    """files: [(filename, camera, raw_bytes)]。camera 允许为空 → 按“未指定”处理。"""
    cfg = cfg or get_settings()
    ruleset = _ruleset(cfg)

    if not files:
        raise PipelineError("NO_PHOTOS", "至少需要上传 1 张门店照片", "photos")
    if len(files) > cfg.max_photos:
        raise PipelineError("TOO_MANY_PHOTOS", f"最多 {cfg.max_photos} 张照片，当前 {len(files)} 张", "photos")

    photos: list[dict] = []
    limit = int(cfg.max_photo_mb * 1024 * 1024)
    for index, (filename, camera, data) in enumerate(files, start=1):
        if len(data) > limit:
            raise PipelineError("IMAGE_TOO_LARGE",
                                f"第 {index} 张照片 {len(data) / 1024 / 1024:.1f}MB 超过上限 {cfg.max_photo_mb}MB",
                                f"photos[{index - 1}]")
        try:
            image = imdecode(data)
        except PipelineError as exc:
            raise PipelineError("INVALID_IMAGE", f"第 {index} 张照片无法解析：{exc.message}",
                                f"photos[{index - 1}].data_base64") from exc
        photos.append({"id": f"p{index}", "filename": filename or f"p{index}.jpg",
                       "camera": (camera or "未指定").strip(), "image": image})

    now = datetime.now()
    meta = {
        "inspection_id": new_inspection_id(now),
        "store_id": store_id.strip(),
        "store_name": store_name.strip(),
        "submitted_at": now.isoformat(timespec="seconds"),
    }

    try:
        report = inspect(photos, meta, cfg, ruleset)
    except Exception as exc:  # 引擎异常不得吞掉上下文
        log.exception("检查执行失败")
        raise PipelineError("MODEL_UNAVAILABLE" if "vlm" in type(exc).__module__ else "INSPECT_FAILED",
                            f"检查执行失败：{type(exc).__name__}: {exc}") from exc

    artifacts: dict[str, str] = {}
    if persist:
        artifacts = persist_report(report, cfg)
    return InspectionOutcome(report=report, artifacts=artifacts)


def persist_report(report: Report, cfg: Settings | None = None) -> dict[str, str]:
    """落库：报告 JSON + HTML 报告 + 追加索引。文件式存储（见 00-foundation 数据模型）。"""
    cfg = cfg or get_settings()
    cfg.ensure_dirs()
    iid = report.inspection_id

    json_path = cfg.data_dir / "inspections" / f"{iid}.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    html_path = cfg.data_dir / "reports" / f"{iid}.html"
    try:
        report_mod.render_html_report(report, media_prefix=f"/media/{iid}", out_path=str(html_path))
    except Exception as exc:
        log.warning("HTML 报告生成失败 %s：%s", iid, exc)

    _append_index(report, cfg)
    return {
        "report_json": str(json_path),
        "report_html": str(html_path),
        "media_dir": str(cfg.data_dir / "media" / iid),
    }


def _append_index(report: Report, cfg: Settings) -> None:
    line = json.dumps({
        "inspection_id": report.inspection_id,
        "store_id": report.store_id,
        "store_name": report.store_name,
        "submitted_at": report.submitted_at,
        "result": report.result.value,
        "provider": report.provider,
        "rules_version": report.rules_version,
        "evidence_sufficiency": report.evidence_sufficiency,
        "summary": report.summary.model_dump(),
    }, ensure_ascii=False)
    with (cfg.data_dir / "index.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def list_inspections(limit: int = 20, cfg: Settings | None = None) -> list[dict]:
    cfg = cfg or get_settings()
    index_path = cfg.data_dir / "index.jsonl"
    if not index_path.exists():
        return []
    rows: list[dict] = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(rows))[: max(1, limit)]


def load_inspection(inspection_id: str, cfg: Settings | None = None) -> Report:
    cfg = cfg or get_settings()
    path = cfg.data_dir / "inspections" / f"{inspection_id}.json"
    if not path.exists():
        raise PipelineError("NOT_FOUND", f"找不到检查记录 {inspection_id}")
    return Report.model_validate_json(path.read_text(encoding="utf-8"))


def report_html_path(inspection_id: str, cfg: Settings | None = None) -> Path:
    cfg = cfg or get_settings()
    return cfg.data_dir / "reports" / f"{inspection_id}.html"
