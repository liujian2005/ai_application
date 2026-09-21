"""HTTP 接口层（FastAPI）。路由与错误体严格按 docs/prd/00-foundation/接口契约总表.md。

启动：python -m agent.cli --serve   或   uvicorn agent.server:app --port 8000
"""
from __future__ import annotations

import base64
import binascii
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .compare import compare
from .config import get_settings
from .contract import ENGINE_VERSION
from .pipeline import (
    PipelineError,
    inspect_batch,
    list_inspections,
    load_inspection,
    report_html_path,
)
from .rules import RuleLibError, load_rules

log = logging.getLogger(__name__)

settings = get_settings()
WEB_DIR = Path(settings.web_dir)
MEDIA_DIR = settings.data_dir / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="服装门店陈列检查助手", version=ENGINE_VERSION,
              description="上传门店照片，输出是否合规/问题/标准/区域/严重度/整改建议/无法判断")


# ─────────────────────────── 请求模型 ───────────────────────────

class PhotoIn(BaseModel):
    filename: str = ""
    camera: str = "未指定"
    data_base64: str = Field(..., description="base64（可带 data: 前缀）")


class InspectIn(BaseModel):
    store_id: str
    store_name: str = ""
    photos: list[PhotoIn]


class ErrorDetail(BaseModel):
    code: str
    message: str
    field: str | None = None


# ─────────────────────────── 错误处理 ───────────────────────────

def error_response(status_code: int, code: str, message: str, field: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": {"code": code,
                                                                     "message": message,
                                                                     "field": field}})


@app.exception_handler(PipelineError)
async def _pipeline_error(_: Request, exc: PipelineError) -> JSONResponse:
    status = 500 if exc.code in {"RULE_LIB_INVALID", "MODEL_UNAVAILABLE", "INSPECT_FAILED"} else 400
    if exc.code == "NOT_FOUND":
        status = 404
    return error_response(status, exc.code, exc.message, exc.field)


@app.exception_handler(StarletteHTTPException)
async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return error_response(exc.status_code, code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    first = (exc.errors() or [{}])[0]
    loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    return error_response(422, "INVALID_REQUEST", first.get("msg", "请求体校验失败"), loc or None)


# ─────────────────────────── 接口 ───────────────────────────

@app.get("/api/health")
async def health() -> dict:
    try:
        ruleset = load_rules(settings.rules_path)
        rules_version, rules_error = ruleset.version, None
    except RuleLibError as exc:
        rules_version, rules_error = None, str(exc)
    return {
        "status": "ok" if not rules_error else "degraded",
        "provider": "mock" if settings.is_mock else "openai_compat",
        "model": settings.model or None,
        "rules_version": rules_version,
        "engine_version": ENGINE_VERSION,
        "rules_error": rules_error,
    }


@app.get("/api/rules")
async def rules() -> dict:
    ruleset = load_rules(settings.rules_path)
    return {
        "rules_version": ruleset.version,
        "updated": ruleset.updated,
        "brand_params": ruleset.brand_params,
        "total": len(ruleset.rules),
        "rules": [
            {
                "id": r.id, "category": r.category, "title": r.title,
                "statement": r.statement, "severity": r.severity.value,
                "method": r.method.value, "cameras": list(r.cameras),
                "requires_human": r.requires_human, "configurable": r.configurable,
                "remediation": r.remediation, "notes": r.notes,
                "is_gate": r.is_gate,
            }
            for r in ruleset.rules
        ],
    }


def _decode(payload: str) -> bytes:
    text = payload.strip()
    if text.startswith("data:"):
        _, _, text = text.partition(",")
    try:
        return base64.b64decode(text, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise PipelineError("INVALID_IMAGE", "base64 解码失败") from exc


@app.post("/api/inspect")
async def inspect_endpoint(payload: InspectIn) -> dict:
    if not payload.store_id.strip():
        raise PipelineError("INVALID_REQUEST", "store_id 不能为空", "store_id")
    files = [(p.filename, p.camera, _decode(p.data_base64)) for p in payload.photos]
    outcome = inspect_batch(files, store_id=payload.store_id, store_name=payload.store_name,
                            cfg=settings)
    return outcome.report.model_dump(mode="json")


@app.get("/api/inspections")
async def inspections(limit: int = 20) -> dict:
    rows = list_inspections(limit=limit, cfg=settings)
    return {"total": len(rows), "items": rows}


@app.get("/api/inspections/{inspection_id}")
async def inspection_detail(inspection_id: str) -> dict:
    return load_inspection(inspection_id, cfg=settings).model_dump(mode="json")


@app.get("/api/inspections/{before_id}/compare/{after_id}")
async def inspection_compare(before_id: str, after_id: str) -> dict:
    """整改闭环：同一门店两次检查的前后对照（只读，不落库）。口径见 F10。"""
    before = load_inspection(before_id, cfg=settings)
    after = load_inspection(after_id, cfg=settings)
    return compare(before, after)


@app.get("/api/inspections/{inspection_id}/report.html")
async def inspection_report(inspection_id: str) -> FileResponse:
    path = report_html_path(inspection_id, cfg=settings)
    if not path.exists():
        raise PipelineError("NOT_FOUND", f"报告不存在：{inspection_id}")
    return FileResponse(path, media_type="text/html; charset=utf-8")


# ─────────────────────────── 静态资源 ───────────────────────────

app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")
if WEB_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="web-assets")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/{filename}")
    async def web_file(filename: str) -> FileResponse:
        target = (WEB_DIR / filename).resolve()
        if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
            raise PipelineError("NOT_FOUND", "非法路径")
        if not target.is_file():
            raise PipelineError("NOT_FOUND", f"资源不存在：{filename}")
        return FileResponse(target)
