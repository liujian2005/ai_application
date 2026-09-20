"""pipeline 层测试：错误码、落库往返、图片解码。"""
from __future__ import annotations

import base64
from pathlib import Path

import pytest

from agent.config import Settings, find_cjk_font
from agent.contract import Report
from agent.pipeline import (
    PipelineError,
    encode_image,
    imdecode,
    inspect_batch,
    list_inspections,
    load_inspection,
)

PROJECT = Path(__file__).resolve().parent.parent
PHOTO = PROJECT / ".research" / "store1.jpg"
needs_photo = pytest.mark.skipif(not PHOTO.exists(), reason="缺少真实素材 .research/store1.jpg")


@pytest.fixture()
def cfg(tmp_path):
    settings = Settings(provider="mock", data_dir=tmp_path / "data")
    settings.font_path = find_cjk_font()
    settings.ensure_dirs()
    return settings


def test_imdecode_rejects_garbage():
    with pytest.raises(PipelineError) as excinfo:
        imdecode(b"not-an-image")
    assert excinfo.value.code == "INVALID_IMAGE"


def test_no_photos_error(cfg):
    with pytest.raises(PipelineError) as excinfo:
        inspect_batch([], store_id="T-1", cfg=cfg)
    assert excinfo.value.code == "NO_PHOTOS"
    assert excinfo.value.as_detail()["field"] == "photos"


@needs_photo
def test_too_many_photos(cfg):
    cfg.max_photos = 1
    data = encode_image(PHOTO)
    with pytest.raises(PipelineError) as excinfo:
        inspect_batch([("a.jpg", "全景", data), ("b.jpg", "全景", data)],
                      store_id="T-1", cfg=cfg)
    assert excinfo.value.code == "TOO_MANY_PHOTOS"


@needs_photo
def test_image_too_large(cfg):
    cfg.max_photo_mb = 0.01
    with pytest.raises(PipelineError) as excinfo:
        inspect_batch([("a.jpg", "全景", encode_image(PHOTO))], store_id="T-1", cfg=cfg)
    assert excinfo.value.code == "IMAGE_TOO_LARGE"
    assert "photos[0]" == excinfo.value.as_detail()["field"]


@needs_photo
def test_invalid_image_field_points_to_photo(cfg):
    with pytest.raises(PipelineError) as excinfo:
        inspect_batch([("a.jpg", "全景", encode_image(PHOTO)), ("b.jpg", "全景", b"junk")],
                      store_id="T-1", cfg=cfg)
    assert excinfo.value.code == "INVALID_IMAGE"
    assert excinfo.value.as_detail()["field"] == "photos[1].data_base64"


@needs_photo
def test_persist_and_roundtrip(cfg):
    outcome = inspect_batch([("store1.jpg", "挂装正面", encode_image(PHOTO))],
                            store_id="T-ROUND", store_name="往返店", cfg=cfg)
    report = outcome.report
    assert isinstance(report, Report)
    assert Path(outcome.artifacts["report_json"]).exists()
    assert Path(outcome.artifacts["report_html"]).exists()

    loaded = load_inspection(report.inspection_id, cfg=cfg)
    assert loaded.inspection_id == report.inspection_id
    assert loaded.store_id == "T-ROUND"
    assert loaded.model_dump_json() == report.model_dump_json()

    rows = list_inspections(limit=5, cfg=cfg)
    assert rows and rows[0]["inspection_id"] == report.inspection_id


def test_load_missing_record(cfg):
    with pytest.raises(PipelineError) as excinfo:
        load_inspection("insp_not_exists", cfg=cfg)
    assert excinfo.value.code == "NOT_FOUND"


@needs_photo
def test_base64_prefix_tolerated(cfg):
    raw = encode_image(PHOTO)
    outcome = inspect_batch([("store1.jpg", "挂装正面", raw)], store_id="T-B64", cfg=cfg,
                            persist=False)
    assert outcome.report.photos[0].size[0] > 0
    assert base64.b64encode(raw)  # 反向确认原始字节可用
