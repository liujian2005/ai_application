"""端到端编排：字节 → 图片 → 判定 → 落库 → 产物。

对外只有三个入口：inspect_batch / list_inspections / load_inspection。
所有校验错误以 PipelineError(code, message, field) 抛出，便于 server 映射成契约错误体。
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from . import report as report_mod
from .config import Settings, get_settings
from .contract import Report, check_submission_invariants, new_inspection_id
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


# ────────────────────────────── 照片指纹与批次键（F11） ──────────────────────────────

def photo_sha256(data: bytes) -> str:
    """照片指纹：原始字节的 sha256（不解码图片——解码慢且会被元数据干扰）。"""
    return hashlib.sha256(data).hexdigest()


def batch_hash(entries: list[tuple[str, str]]) -> str:
    """批次键：对 sorted((camera, photo_sha256)) 做 sha256。

    - **顺序无关**：同一批照片换个上传顺序仍命中（排序后参与散列）；
    - **机位进键**：同一张照片标不同机位 = 不同检查，不该命中。
    """
    items = sorted((str(camera or ""), str(sha)) for camera, sha in entries)
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_timestamp(value) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if stamp.tzinfo is not None:            # 老行可能带时区，统一成本地朴素时间再比较
        stamp = stamp.astimezone().replace(tzinfo=None)
    return stamp


def _within_window(submitted_at, now: datetime, minutes: float) -> bool:
    stamp = _parse_timestamp(submitted_at)
    if stamp is None:
        return False
    elapsed = now - stamp
    return timedelta(0) <= elapsed <= timedelta(minutes=max(0.0, float(minutes)))


def _read_index(cfg: Settings) -> list[dict]:
    """读取 index.jsonl 全部行（追加顺序）；空行与坏行跳过，老行缺字段不影响读取。"""
    index_path = cfg.data_dir / "index.jsonl"
    if not index_path.exists():
        return []
    rows: list[dict] = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _last_batch_row(rows: list[dict], batch_hash_value: str, store_id: str | None = None) -> dict | None:
    """最近一次同批次记录（取追加顺序里的最后一条，只报一条不报一串）。

    ``store_id`` 非空时只找该门店的行（幂等判定用）；为空时找任意门店的行（复用检测用）。
    老行没有 ``batch_hash`` → 跳过（真实 ``data/index.jsonl`` 里就存在这种行）。
    """
    if not batch_hash_value:
        return None
    for row in reversed(rows):
        if str(row.get("batch_hash") or "") != batch_hash_value:
            continue
        if store_id is not None and str(row.get("store_id") or "").strip() != store_id:
            continue
        return row
    return None


def _known_ids(rows: list[dict]) -> set[str]:
    return {str(row.get("inspection_id") or "") for row in rows}


def _ruleset(cfg: Settings) -> RuleSet:
    try:
        return load_rules(cfg.rules_path)
    except RuleLibError as exc:
        raise PipelineError("RULE_LIB_INVALID", str(exc)) from exc


def inspect_batch(files: list[tuple[str, str, bytes]], store_id: str, store_name: str = "",
                  cfg: Settings | None = None, persist: bool = True,
                  client=None) -> InspectionOutcome:
    """files: [(filename, camera, raw_bytes)]。camera 允许为空 → 按“未指定”处理。

    ``persist=False``（测试用）不做幂等：不写索引也就无从查，行为与加幂等前一致。
    """
    cfg = cfg or get_settings()
    ruleset = _ruleset(cfg)

    if not files:
        raise PipelineError("NO_PHOTOS", "至少需要上传 1 张门店照片", "photos")
    if len(files) > cfg.max_photos:
        raise PipelineError("TOO_MANY_PHOTOS", f"最多 {cfg.max_photos} 张照片，当前 {len(files)} 张", "photos")

    photos: list[dict] = []
    fingerprints: list[tuple[str, str]] = []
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
        cam = (camera or "未指定").strip()
        photos.append({"id": f"p{index}", "filename": filename or f"p{index}.jpg",
                       "camera": cam, "image": image})
        fingerprints.append((cam, photo_sha256(data)))

    batch = batch_hash(fingerprints)
    photo_hashes = [sha for _, sha in fingerprints]

    now = datetime.now()
    store = store_id.strip()
    rows = _read_index(cfg) if persist else []
    same_store_hit = _last_batch_row(rows, batch, store_id=store)
    hit = _last_batch_row(rows, batch)
    known_ids = _known_ids(rows)

    # ① 幂等：同门店 + 同批照片 + 窗口内 → 短路复用（不跑引擎、不消耗模型、不新建记录）
    if same_store_hit is not None and _within_window(same_store_hit.get("submitted_at"), now,
                                                     cfg.idempotency_window_minutes):
        iid = str(same_store_hit.get("inspection_id") or "")
        try:
            existing = load_inspection(iid, cfg=cfg)
        except PipelineError:      # 索引有行但报告文件已被清理 → 不做幂等，照常新建
            log.warning("幂等命中 %s 但报告文件缺失，按新提交处理", iid)
        else:
            existing.duplicate_of = iid
            problems = check_submission_invariants(existing, known_ids, reused=True)
            if problems:
                raise PipelineError("INSPECT_FAILED", "报告违反契约不变量：\n  - " + "\n  - ".join(problems))
            log.info("幂等短路：门店 %s 同批照片命中 %s（窗口 %.1f 分钟）",
                     store, iid, cfg.idempotency_window_minutes)
            return InspectionOutcome(report=existing)

    meta = {
        "inspection_id": new_inspection_id(now),
        "store_id": store,
        "store_name": store_name.strip(),
        "submitted_at": now.isoformat(timespec="seconds"),
    }

    try:
        report = inspect(photos, meta, cfg, ruleset, client=client)
    except Exception as exc:  # 引擎异常不得吞掉上下文
        log.exception("检查执行失败")
        raise PipelineError("MODEL_UNAVAILABLE" if "vlm" in type(exc).__module__ else "INSPECT_FAILED",
                            f"检查执行失败：{type(exc).__name__}: {exc}") from exc

    # ② 复用检测：命中（超窗 或 跨门店）→ 照常新建，仅标记最近一次同批记录，交督导核实（不阻断）
    if hit is not None:
        report.photo_reuse_of = str(hit.get("inspection_id") or "")
        problems = check_submission_invariants(report, known_ids)
        if problems:
            raise PipelineError("INSPECT_FAILED", "报告违反契约不变量：\n  - " + "\n  - ".join(problems))

    artifacts: dict[str, str] = {}
    if persist:
        artifacts = persist_report(report, cfg, batch_hash=batch, photo_hashes=photo_hashes)
    return InspectionOutcome(report=report, artifacts=artifacts)


def persist_report(report: Report, cfg: Settings | None = None, batch_hash: str = "",
                   photo_hashes: list[str] | None = None) -> dict[str, str]:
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

    _append_index(report, cfg, batch_hash=batch_hash, photo_hashes=photo_hashes)
    return {
        "report_json": str(json_path),
        "report_html": str(html_path),
        "media_dir": str(cfg.data_dir / "media" / iid),
    }


def _append_index(report: Report, cfg: Settings, batch_hash: str = "",
                  photo_hashes: list[str] | None = None) -> None:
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
        # F11 追加字段；老行没有这两个键，读取侧一律用 .get（向后兼容）
        "batch_hash": batch_hash,
        "photo_hashes": list(photo_hashes or []),
    }, ensure_ascii=False)
    with (cfg.data_dir / "index.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def list_inspections(limit: int = 20, cfg: Settings | None = None) -> list[dict]:
    cfg = cfg or get_settings()
    return list(reversed(_read_index(cfg)))[: max(1, limit)]


def load_inspection(inspection_id: str, cfg: Settings | None = None) -> Report:
    cfg = cfg or get_settings()
    path = cfg.data_dir / "inspections" / f"{inspection_id}.json"
    if not path.exists():
        raise PipelineError("NOT_FOUND", f"找不到检查记录 {inspection_id}")
    return Report.model_validate_json(path.read_text(encoding="utf-8"))


def report_html_path(inspection_id: str, cfg: Settings | None = None) -> Path:
    cfg = cfg or get_settings()
    return cfg.data_dir / "reports" / f"{inspection_id}.html"
