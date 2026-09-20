"""[05] vlm.py 测试：mock 可复现性与标注、双模式选择、真实链路（假 HTTP 层）解析容错与坐标换算。

假 HTTP 层通过 monkeypatch ``requests.post`` 实现，不发真实请求；
真实链路的实网验证见 docs/output/真实链路验证.md（无 Key 时不产出）。
"""
from __future__ import annotations

import base64
import dataclasses as dc
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import requests
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import vlm as vlm_mod
from agent.config import Settings
from agent.vlm import MockVLM, OpenAICompatVLM, get_client

RULES_PATH = ROOT / "agent" / "rules.yaml"


# ────────────────────────────── 测试夹具 ──────────────────────────────

@dc.dataclass(frozen=True)
class FakeRule:
    """与 contract 中 rules.Rule 同构的最小替身（rules.py 由另一模块负责）。"""

    id: str
    category: str
    title: str
    statement: str
    source: str = ""
    severity: str = "低"
    method: str = "vlm_semantic"
    cameras: tuple = ()
    applicable: dict = dc.field(default_factory=dict)
    threshold: dict = dc.field(default_factory=dict)
    observation: str | None = None
    on_low_confidence: str = "suspect"
    requires_human: bool = False
    remediation: str = ""


_RULES_DOC: dict | None = None


def _rule(rule_id: str) -> FakeRule:
    """从 agent/rules.yaml 取真实规则条文构造替身，避免测试里另写一套口径。"""
    global _RULES_DOC
    if _RULES_DOC is None:
        _RULES_DOC = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    for item in _RULES_DOC["rules"]:
        if item["id"] == rule_id:
            return FakeRule(
                id=item["id"],
                category=item["category"],
                title=item["title"],
                statement=item["statement"],
                source=str(item.get("source", "")),
                severity=str(item.get("severity", "低")),
                method=str(item.get("method", "vlm_semantic")),
                cameras=tuple(item.get("cameras") or ()),
                applicable=dict(item.get("applicable") or {}),
                threshold=dict(item.get("threshold") or {}),
                observation=item.get("observation"),
                on_low_confidence=str(item.get("on_low_confidence", "suspect")),
                requires_human=bool(item.get("requires_human", False)),
                remediation=str(item.get("remediation", "")),
            )
    raise KeyError(rule_id)


def _photo_with_blob(width: int = 800, height: int = 600,
                     box: tuple[int, int, int, int] = (250, 340, 460, 220)) -> np.ndarray:
    """浅灰底 + 下半部一大块深色紧致矩形：模拟地面上的大件杂物/纸箱。"""
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    x, y, bw, bh = box
    img[y:y + bh, x:x + bw] = 40
    return img


def _clean_photo(width: int = 640, height: int = 480) -> np.ndarray:
    """上下两块均匀亮度、无孤立紧致连通域：模拟干净地面。"""
    img = np.full((height, width, 3), 100, dtype=np.uint8)
    img[height // 2:] = 150
    return img


def _real_cfg(**overrides) -> Settings:
    base = dict(provider="openai_compat", base_url="https://api.test/v1",
                api_key="sk-unit-test-key-0001", model="qwen-vl-max", timeout=7)
    base.update(overrides)
    return Settings(**base)


@dc.dataclass
class FakeResponse:
    status_code: int = 200
    text: str = ""


def _chat(content: str) -> str:
    """OpenAI 兼容响应体（模型输出放在 choices[0].message.content）。"""
    return json.dumps({"id": "chatcmpl-test", "object": "chat.completion",
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]},
                      ensure_ascii=False)


class FakePost:
    """假 HTTP 层：记录请求，按序返回预置响应（用尽后复用最后一个）。"""

    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, url, json=None, headers=None, timeout=None, **kwargs):
        self.calls.append({"url": url, "json": json, "headers": headers or {}, "timeout": timeout})
        item = self._responses[min(len(self.calls) - 1, len(self._responses) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item


def _install(monkeypatch, responses: list) -> FakePost:
    fake = FakePost(responses)
    monkeypatch.setattr(vlm_mod.requests, "post", fake)
    return fake


def _posted_image(call: dict) -> tuple[int, int]:
    url = call["json"]["messages"][-1]["content"][-1]["image_url"]["url"]
    assert url.startswith("data:image/"), url[:32]
    payload = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(payload)) as im:
        return im.size


def _posted_prompt(call: dict) -> str:
    return call["json"]["messages"][-1]["content"][0]["text"]


# ────────────────────────────── MockVLM：可复现与诚实标注 ──────────────────────────────

def test_mock_is_reproducible_across_calls_and_instances():
    rule, img = _rule("CS-002"), _photo_with_blob()
    results = [MockVLM().judge(img, rule) for _ in range(3)]
    assert [dc.asdict(r) for r in results] == [dc.asdict(results[0])] * 3
    assert dc.asdict(MockVLM().judge(img, rule)) == dc.asdict(results[0])
    assert results[0].hit is True
    assert results[0].bbox == [250, 340, 460, 220]


def test_mock_provider_and_demo_prefix_and_basis():
    mock = MockVLM()
    assert mock.provider == "mock" and mock.model is None
    for rule_id in ("CS-001", "CS-002", "PT-003", "HG-001", "DP-001", "CS-003", "MD-004"):
        img = _photo_with_blob() if rule_id in ("CS-001", "CS-002") else _clean_photo()
        res = mock.judge(img, _rule(rule_id), bbox=[0, 0, img.shape[1], img.shape[0]])
        assert res.raw["mock"] is True and res.raw["provider"] == "mock"
        assert isinstance(res.raw["basis"], str) and res.raw["basis"]
        if res.issue is not None:
            assert res.issue.startswith("[演示模式]"), (rule_id, res.issue)
        if res.hit:
            assert res.bbox, f"{rule_id}: 命中必须给出 bbox（引擎对 finding 有 bbox 硬约束）"


def test_mock_band_decision_on_dirt_rules():
    rule = _rule("CS-001")
    hit = MockVLM().judge(_photo_with_blob(), rule)
    assert hit.hit is True and hit.confidence >= 0.70 and "疑似" in hit.issue

    miss = MockVLM().judge(_clean_photo(), rule)
    assert miss.hit is False and miss.issue is None and miss.bbox is None
    assert miss.raw["metrics"]["blob_ratio"] <= 0.06

    dark = MockVLM().judge(np.full((200, 200, 3), 20, dtype=np.uint8), rule)
    assert dark.hit is None and "证据不足" in dark.issue

    # 绝大部分区域都偏暗（>60%）→ 不属于"局部杂物"，必须拒绝给结论而不是报命中
    mostly_dark = np.full((200, 200, 3), 70, dtype=np.uint8)
    mostly_dark[:60] = 190
    whole_dark = MockVLM().judge(mostly_dark, rule)
    assert whole_dark.hit is None and "无法认定" in whole_dark.issue

    # 显著的暗块出现在画面上半部 → 不作为地面杂物
    upper = _photo_with_blob()
    upper[:] = 128
    upper[40:260, 250:710] = 40
    assert MockVLM().judge(upper, rule).hit is None


def test_mock_abstains_on_rules_it_cannot_judge():
    for rule_id in ("HG-001", "DP-001", "MD-003", "SH-001", "PT-003", "CS-006"):
        res = MockVLM().judge(_photo_with_blob(), _rule(rule_id))
        assert res.hit is None, rule_id
        assert res.confidence == 0.0
        assert res.issue.startswith("[演示模式]")
        assert "证据不足" in res.issue
    human = MockVLM().judge(_photo_with_blob(), _rule("CS-005"))
    assert human.hit is None and "人工" in human.issue


def test_mock_region_quality_fail_is_insufficient_evidence():
    res = MockVLM().judge(_photo_with_blob(), _rule("CS-002"),
                          context={"region_status": "fail", "camera": "全景"})
    assert res.hit is None and res.confidence < 0.5 and "质量" in res.issue


def test_mock_bbox_is_in_original_coordinates():
    img = _photo_with_blob()
    res = MockVLM().judge(img, _rule("CS-002"), bbox=[100, 200, 600, 380])
    assert res.hit is True
    assert res.raw["blob_box_crop"] == [150, 140, 450, 220]
    assert res.bbox == [250, 340, 450, 220]


def test_mock_never_touches_network(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("MockVLM 不得发起任何网络请求")

    monkeypatch.setattr(vlm_mod.requests, "post", boom)
    MockVLM().judge(_clean_photo(), _rule("CS-002"))
    get_client(Settings()).judge(_clean_photo(), _rule("PT-003"))


def test_mock_survives_bad_image():
    for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8), "no-such-file.jpg"):
        res = MockVLM().judge(bad, _rule("CS-002"))
        assert res.hit is None and res.bbox is None
        assert res.raw["mock"] is True and res.issue.startswith("[演示模式]")


def test_stable_hash_is_independent_of_pythonhashseed():
    code = ("import sys; sys.path.insert(0, r'{root}'); "
            "from agent.vlm import _stable_hash; print(_stable_hash('CS-002'), _stable_hash('CS-001'))")
    outs = []
    for seed in ("1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run([sys.executable, "-c", code.format(root=ROOT)],
                              capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stderr
        outs.append(proc.stdout.strip())
    assert outs[0] == outs[1] and outs[0]


# ────────────────────────────── get_client：双模式选择 ──────────────────────────────

def test_get_client_returns_mock_without_key(caplog):
    assert isinstance(get_client(Settings()), MockVLM)
    assert isinstance(get_client(Settings(provider="mock")), MockVLM)
    with caplog.at_level("INFO"):
        client = get_client(Settings(provider="openai_compat", api_key="",
                                     base_url="https://api.test/v1", model="qwen-vl-max"))
    assert isinstance(client, MockVLM) and client.provider == "mock"
    assert "API Key" in caplog.text


def test_get_client_downgrades_when_config_incomplete(caplog):
    key = "sk-canary-downgrade-0002"
    with caplog.at_level("WARNING"):
        missing_base = get_client(Settings(provider="openai_compat", api_key=key,
                                           base_url="", model="qwen-vl-max"))
        missing_model = get_client(Settings(provider="openai_compat", api_key=key,
                                            base_url="https://api.test/v1", model=""))
    assert isinstance(missing_base, MockVLM) and isinstance(missing_model, MockVLM)
    assert "降级" in caplog.text and "VLM_BASE_URL" in caplog.text and "VLM_MODEL" in caplog.text
    assert key not in caplog.text


def test_get_client_returns_real_client_when_configured(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat('{"hit": null, "confidence": 0.1}'))])
    client = get_client(_real_cfg())
    assert isinstance(client, OpenAICompatVLM)
    assert client.provider == "openai_compat" and client.model == "qwen-vl-max"
    client.judge(_clean_photo(), _rule("CS-002"))
    call = fake.calls[0]
    assert call["url"] == "https://api.test/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-unit-test-key-0001"
    assert call["timeout"] == 7


# ────────────────────────────── 真实链路：解析容错与坐标换算 ──────────────────────────────

def test_parse_fenced_json(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat(
        '```json\n{"hit": true, "confidence": 0.82, "issue": "地面有纸箱", "bbox": [10, 20, 30, 40]}\n```'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is True and res.confidence == 0.82 and res.issue == "地面有纸箱"
    assert res.bbox and len(res.bbox) == 4 and res.bbox[2] > 0 and res.bbox[3] > 0
    assert len(fake.calls) == 1


def test_hit_without_issue_gets_marked_fallback(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat('{"hit": true, "confidence": 0.8, "bbox": [10, 20, 30, 40]}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is True
    assert res.issue and "无纸箱" in res.issue      # Finding.issue 必填，缺省文案含规则标题
    assert res.raw["issue_fallback"] is True


def test_parse_json_with_surrounding_text(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat(
        '判断结果如下：\n{"hit": false, "confidence": 0.71, "issue": null, "bbox": null}\n以上为本次结论。'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is False and res.confidence == 0.71 and res.issue is None and res.bbox is None


def test_parse_bare_json_body_and_error_envelope(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, '{"hit": null, "confidence": 0.2, "issue": "画面过暗"}')])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is None and res.confidence == 0.2 and res.issue == "画面过暗"

    _install(monkeypatch, [FakeResponse(200, '{"error": {"message": "internal"}}')])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is None and res.issue == "模型返回无法解析" and res.raw["error"]


def test_unparsable_response_returns_none_without_raising(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat("这张照片看不出明显问题，建议人工复核。"))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is None and res.confidence == 0.0
    assert res.issue == "模型返回无法解析"
    assert res.raw["error"] and res.raw["status"] == 200


def test_missing_hit_field_is_handled(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat('{"confidence": 0.9, "issue": "看起来没问题"}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is None and "缺少 hit" in res.issue and res.raw["error"] == "missing hit field"


def test_tolerant_scalar_coercion(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat(
        '{"hit": "true", "confidence": 85, "issue": "地面有杂物", "bbox": [30, 40, 100, 80]}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is True and res.confidence == 0.85 and res.bbox


def test_bbox_is_mapped_back_to_original_coordinates(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat(
        '{"hit": true, "confidence": 0.8, "issue": "有纸箱", "bbox": [100, 60, 200, 150]}'))])
    cfg = _real_cfg()
    box = [300, 200, 400, 300]
    res = OpenAICompatVLM(cfg).judge(np.zeros((900, 1200, 3), dtype=np.uint8), _rule("CS-002"), bbox=box)
    sent_w, sent_h = _posted_image(fake.calls[0])
    assert (sent_w, sent_h) == (683, 512)          # 裁剪 400×300 短边不足 512px → 放大
    sx, sy = 400 / sent_w, 300 / sent_h
    expected = [300 + round(100 * sx), 200 + round(60 * sy), round(200 * sx), round(150 * sy)]
    assert res.bbox is not None
    for got, want in zip(res.bbox, expected):
        assert abs(got - want) <= 2, (res.bbox, expected)
    assert box[0] <= res.bbox[0] and res.bbox[0] + res.bbox[2] <= box[0] + box[2] + 2
    assert box[1] <= res.bbox[1] and res.bbox[1] + res.bbox[3] <= box[1] + box[3] + 2
    assert res.raw["crop_box"] == box and res.raw["orig_size"] == [1200, 900]


def test_bbox_identity_when_no_resize(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat(
        '{"hit": true, "confidence": 0.8, "issue": "有杂物", "bbox": [100, 60, 200, 150]}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(np.zeros((900, 1200, 3), dtype=np.uint8), _rule("CS-002"))
    assert _posted_image(fake.calls[0]) == (1200, 900)
    assert res.bbox == [100, 60, 200, 150]


def test_large_crop_is_downscaled(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat('{"hit": null, "confidence": 0.2}'))])
    OpenAICompatVLM(_real_cfg()).judge(np.zeros((1200, 4000, 3), dtype=np.uint8), _rule("CS-002"))
    width, height = _posted_image(fake.calls[0])
    assert max(width, height) == 2048


def test_hit_without_bbox_falls_back_to_crop_region(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat('{"hit": true, "confidence": 0.9, "issue": "有杂物"}'))])
    box = [120, 80, 400, 300]
    res = OpenAICompatVLM(_real_cfg()).judge(np.zeros((900, 1200, 3), dtype=np.uint8),
                                             _rule("CS-002"), bbox=box)
    assert res.hit is True and res.bbox == box
    assert res.raw["bbox_fallback"] == "crop_box"


def test_prompt_carries_rule_camera_params_and_coordinate_basis(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat('{"hit": null, "confidence": 0.3}'))])
    context = {"camera": "价签近景",
               "brand_params": {"price_tag_group_rule": "同一层板或同一挂杆为一组"},
               "task_hint": "本组共 4 件"}
    OpenAICompatVLM(_real_cfg()).judge(np.zeros((900, 1200, 3), dtype=np.uint8),
                                       _rule("PT-001"), bbox=[100, 100, 400, 300], context=context)
    prompt = _posted_prompt(fake.calls[0])
    assert "PT-001" in prompt and "价签近景" in prompt
    assert "同一层板或同一挂杆为一组" in prompt and "本组共 4 件" in prompt
    assert "证据不足" in prompt and "不允许猜测" in prompt and '"hit"' in prompt
    sent_w, sent_h = _posted_image(fake.calls[0])
    assert f"{sent_w}×{sent_h}" in prompt
    assert sent_w / sent_h == pytest.approx(400 / 300, rel=0.02)


def test_null_hit_prompt_asks_for_reason(monkeypatch):
    """hit=null 时必须让模型说明原因（否则 cannot_judge.reason 里没有模型原话）。"""
    fake = _install(monkeypatch, [FakeResponse(200, _chat('{"hit": null, "confidence": 0.2}'))])
    OpenAICompatVLM(_real_cfg()).judge(_clean_photo(), _rule("CS-002"))
    prompt = _posted_prompt(fake.calls[0])
    system = fake.calls[0]["json"]["messages"][0]["content"]
    assert "说明无法判断的原因" in prompt
    assert "说明原因" in system


# ────────────────────────────── 计数模式（observation=count）─────────────────────────────

def test_count_mode_prompt_and_parsing(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat(
        '{"count": 7, "confidence": 0.9, "issue": "中间层深色牛仔裤堆叠共 7 件"}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("DP-001"))
    assert res.count == 7 and res.hit is None
    assert res.confidence == 0.9 and "牛仔裤" in res.issue
    assert res.raw["observation"] == "count"
    prompt = _posted_prompt(fake.calls[0])
    system = fake.calls[0]["json"]["messages"][0]["content"]
    assert '"count"' in prompt and '"hit"' not in prompt
    assert "不要判断是否违规" in prompt
    assert '"count"' in system and "绝对禁止猜测" in system


def test_count_mode_null_count_keeps_reason(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat(
        '{"count": null, "confidence": 0.3, "issue": "该堆被购物袋遮挡，数不清件数"}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("DP-001"))
    assert res.count is None and res.hit is None
    assert "遮挡" in res.issue


def test_count_mode_missing_count_field_is_parse_error(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat('{"confidence": 0.9, "issue": "看起来没问题"}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("DP-001"))
    assert res.count is None and "缺少 count" in res.issue
    assert res.raw["error"] == "missing count field"


def test_coerce_count_accepts_only_integers():
    assert vlm_mod._coerce_count(7) == 7
    assert vlm_mod._coerce_count("7 件") == 7
    assert vlm_mod._coerce_count(7.4) == 7
    for bad in (None, True, "null", "", "数不清", "约五六件", -3, {"n": 1}):
        assert vlm_mod._coerce_count(bad) is None, bad



# ────────────────────────────── 重试、降级与异常安全 ──────────────────────────────

def test_timeout_is_retried_once_then_succeeds(monkeypatch):
    fake = _install(monkeypatch, [requests.Timeout("read timeout"),
                                 FakeResponse(200, _chat('{"hit": null, "confidence": 0.25}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert len(fake.calls) == 2
    assert res.hit is None and res.confidence == 0.25


def test_all_attempts_failing_stays_safe(monkeypatch):
    fake = _install(monkeypatch, [requests.ConnectionError("connection refused")])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert len(fake.calls) == 2          # 首次 + 1 次重试
    assert res.hit is None and res.confidence == 0.0
    assert "未判定" in res.issue and res.raw["error"]


def test_auth_error_is_not_retried(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(401, '{"error": {"message": "unauthorized"}}')])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert len(fake.calls) == 1
    assert res.hit is None and "401" in res.raw["error"]


def test_response_format_fallback(monkeypatch):
    payloads: list[dict] = []

    def post(url, json=None, headers=None, timeout=None, **kwargs):
        payloads.append(json)
        if "response_format" in json:
            return FakeResponse(400, '{"error": {"message": "response_format is not supported"}}')
        return FakeResponse(200, _chat('{"hit": true, "confidence": 0.77, "issue": "有纸箱", "bbox": [5, 5, 30, 30]}'))

    monkeypatch.setattr(vlm_mod.requests, "post", post)
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is True and res.confidence == 0.77
    assert len(payloads) == 2
    assert "response_format" in payloads[0] and "response_format" not in payloads[1]


def test_negative_bbox_values_are_clamped(monkeypatch):
    _install(monkeypatch, [FakeResponse(200, _chat('{"hit": true, "confidence": 0.3, "bbox": [-5, -5, 10, 10]}'))])
    res = OpenAICompatVLM(_real_cfg()).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is True and res.bbox is not None
    assert res.bbox[0] >= 0 and res.bbox[1] >= 0 and res.bbox[2] > 0 and res.bbox[3] > 0


def test_bad_image_never_calls_network_and_never_raises(monkeypatch):
    fake = _install(monkeypatch, [FakeResponse(200, _chat('{"hit": true}'))])
    for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8), "no-such-file.jpg"):
        res = OpenAICompatVLM(_real_cfg()).judge(bad, _rule("CS-002"))
        assert res.hit is None and res.bbox is None and res.raw["error"] == "image_unreadable"
    assert fake.calls == []


# ────────────────────────────── 自一致性采样 ──────────────────────────────

def test_self_consistency_conflict_downgrades_confidence(monkeypatch):
    cfg = _real_cfg(self_consistency_n=3)
    hit = '{"hit": true, "confidence": 0.9, "issue": "有纸箱", "bbox": [10, 10, 60, 60]}'
    miss = '{"hit": false, "confidence": 0.8, "issue": null, "bbox": null}'
    fake = _install(monkeypatch, [FakeResponse(200, _chat(hit)),
                                  FakeResponse(200, _chat(miss)),
                                  FakeResponse(200, _chat(hit))])
    res = OpenAICompatVLM(cfg).judge(_photo_with_blob(), _rule("CS-002"))
    assert len(fake.calls) == 3
    assert res.hit is True and res.confidence < 0.5
    assert res.bbox is not None
    assert res.raw["self_consistency"]["consistent"] is False
    assert res.raw["self_consistency"]["hits"] == [True, False, True]
    assert "不一致" in res.issue and fake.calls[0]["json"]["temperature"] == 0.3


def test_self_consistency_agreement_averages_confidence(monkeypatch):
    cfg = _real_cfg(self_consistency_n=2)
    _install(monkeypatch, [FakeResponse(200, _chat(
        '{"hit": true, "confidence": 0.9, "issue": "有杂物", "bbox": [10, 10, 60, 60]}')),
        FakeResponse(200, _chat(
            '{"hit": true, "confidence": 0.7, "issue": "有杂物", "bbox": [12, 12, 60, 60]}'))])
    res = OpenAICompatVLM(cfg).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is True and 0.7 <= res.confidence <= 0.85
    assert res.raw["self_consistency"]["consistent"] is True
    assert len(res.raw["samples"]) == 2


def test_self_consistency_split_has_no_hit(monkeypatch):
    cfg = _real_cfg(self_consistency_n=2)
    _install(monkeypatch, [FakeResponse(200, _chat('{"hit": true, "confidence": 0.9, "issue": "有杂物"}')),
                           FakeResponse(200, _chat('{"hit": false, "confidence": 0.9}'))])
    res = OpenAICompatVLM(cfg).judge(_photo_with_blob(), _rule("CS-002"))
    assert res.hit is None and res.confidence < 0.5 and "无法判断" in res.issue


# ────────────────────────────── 凭据治理 ──────────────────────────────

def test_api_key_never_leaks_into_logs_or_results(monkeypatch, caplog):
    key = "sk-LIVE-CANARY-7f3e9d2c1b8a"
    cfg = _real_cfg(api_key=key)
    error_body = json.dumps({"error": {"message": f"invalid api key: {key}", "key": key}})
    scenarios = [
        [FakeResponse(401, error_body)],
        [FakeResponse(200, f"upstream error for key {key}")],
        [requests.ConnectionError(f"failed to authenticate with {key}")],
    ]
    for responses in scenarios:
        caplog.clear()
        fake = _install(monkeypatch, responses)
        with caplog.at_level("DEBUG"):
            res = OpenAICompatVLM(cfg).judge(_photo_with_blob(), _rule("CS-002"))
        assert res.hit is None
        assert key in fake.calls[0]["headers"]["Authorization"]      # 正向对照：Key 确实发出去了
        bundle = json.dumps(dc.asdict(res), ensure_ascii=False, default=str) + caplog.text + str(res.issue)
        assert key not in bundle


def test_redact_helper_covers_generic_key_shapes():
    assert "sk-abcdef123456" not in vlm_mod._redact("Authorization: Bearer sk-abcdef123456")
    assert "topsecret" not in vlm_mod._redact("failed with topsecret", "topsecret")
    assert vlm_mod._redact("plain message") == "plain message"
