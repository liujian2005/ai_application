"""HTTP 接口测试：契约字段、错误体格式、静态资源、防目录穿越。"""
from __future__ import annotations

import base64
import importlib
import os
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
PHOTO = PROJECT / ".research" / "store1.jpg"
needs_photo = pytest.mark.skipif(not PHOTO.exists(), reason="缺少真实素材 .research/store1.jpg")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api-data")
    os.environ["DATA_DIR"] = str(tmp)
    os.environ["VLM_PROVIDER"] = "mock"

    from fastapi.testclient import TestClient

    import agent.config
    import agent.server

    importlib.reload(agent.config)
    importlib.reload(agent.server)
    with TestClient(agent.server.app) as test_client:
        yield test_client


def _payload(names=("store1.jpg",), camera="挂装正面"):
    photos = []
    for name in names:
        data = base64.b64encode((PROJECT / ".research" / name).read_bytes()).decode()
        photos.append({"filename": name, "camera": camera, "data_base64": data})
    return {"store_id": "API-TEST", "store_name": "接口测试店", "photos": photos}


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] in {"ok", "degraded"}
    assert body["provider"] == "mock"
    assert body["rules_version"]
    assert body["engine_version"]


def test_rules_endpoint(client):
    body = client.get("/api/rules").json()
    assert body["total"] >= 20
    assert any(rule["id"] == "MD-004" and rule["requires_human"] for rule in body["rules"])
    assert all(rule["statement"] for rule in body["rules"])


@needs_photo
def test_inspect_contract(client):
    response = client.post("/api/inspect", json=_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    for key in ("inspection_id", "result", "result_reason", "evidence_sufficiency", "summary",
                "photos", "findings", "suspects", "cannot_judge", "provider", "rules_version",
                "engine_version", "disclaimer"):
        assert key in body, f"缺少契约字段 {key}"
    assert body["result"] in {"合规", "不合规", "无法判断"}
    assert body["provider"] == "mock"
    assert body["summary"]["total_rules"] == 27
    assert ("演示模式" in body["result_reason"]
            or any("演示模式" in item["reason"] for item in body["cannot_judge"]))
    for finding in body["findings"] + body["suspects"]:
        assert finding["bbox"] and finding["evidence_url"]
        assert finding["severity"] in {"高", "中", "低"}
        if finding["severity"] == "高":
            assert finding["requires_human"] is True


def test_inspect_no_photos_error_body(client):
    response = client.post("/api/inspect", json={"store_id": "X", "photos": []})
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == "NO_PHOTOS"
    assert detail["field"] == "photos"


def test_validation_error_body(client):
    response = client.post("/api/inspect", json={"store_name": "缺少 store_id"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert set(detail) >= {"code", "message"}
    assert detail["code"] == "INVALID_REQUEST"


def test_unknown_inspection_404(client):
    response = client.get("/api/inspections/insp_not_exists")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "NOT_FOUND"


@needs_photo
def test_report_html_and_media(client):
    body = client.post("/api/inspect", json=_payload()).json()
    iid = body["inspection_id"]

    html = client.get(f"/api/inspections/{iid}/report.html")
    assert html.status_code == 200
    assert "text/html" in html.headers["content-type"]
    assert any(word in html.text for word in ("合规", "不合规", "无法判断"))

    entries = body["findings"] + body["suspects"]
    if entries:
        media = client.get(entries[0]["evidence_url"])
        assert media.status_code == 200
        assert len(media.content) > 500

    annotated = body["photos"][0]["quality"]["annotated_url"]
    assert client.get(annotated).status_code == 200


def test_media_path_traversal_blocked(client):
    response = client.get("/media/../../agent/config.py")
    assert response.status_code in {400, 403, 404}
    assert "api_key" not in response.text.lower()
