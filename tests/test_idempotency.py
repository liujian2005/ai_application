"""F11：提交幂等 + 照片复用检测（幂等与复用检测必须行为分离）。

真实验收口径见 docs/prd/10-features/F11-提交幂等与照片复用检测.md。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.config import Settings, find_cjk_font, get_settings
from agent.contract import Report, Result, check_submission_invariants
from agent.pipeline import (
    batch_hash,
    encode_image,
    inspect_batch,
    list_inspections,
    load_inspection,
    photo_sha256,
)

PROJECT = Path(__file__).resolve().parent.parent
PHOTO_A = PROJECT / ".research" / "store1.jpg"
PHOTO_B = PROJECT / ".research" / "store2.jpg"
PHOTO_C = PROJECT / ".research" / "store3.jpg"
needs_photos = pytest.mark.skipif(
    not all(p.exists() for p in (PHOTO_A, PHOTO_B, PHOTO_C)),
    reason="缺少真实素材 .research/store1..3.jpg")


class CountingVLM:
    """注入用的假 client：转发给 MockVLM，只统计 judge 调用次数（证明没消耗模型调用）。"""

    provider = "mock"
    model = None

    def __init__(self) -> None:
        from agent.vlm import MockVLM

        self._inner = MockVLM()
        self.calls = 0

    def judge(self, img, rule, bbox=None, context=None):
        self.calls += 1
        return self._inner.judge(img, rule, bbox, context)


@pytest.fixture()
def cfg(tmp_path):
    settings = Settings(provider="mock", data_dir=tmp_path / "data")
    settings.font_path = find_cjk_font()
    settings.ensure_dirs()
    return settings


@pytest.fixture()
def client():
    return CountingVLM()


def _batch(*photos) -> list[tuple[str, str, bytes]]:
    """[(路径, 机位)] → inspect_batch 的 files 参数。"""
    return [(path.name, camera, encode_image(path)) for path, camera in photos]


TWO_PHOTOS = ((PHOTO_A, "挂装正面"), (PHOTO_B, "侧挂区"))


def _rows(cfg: Settings) -> list[dict]:
    return [json.loads(line) for line in (cfg.data_dir / "index.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]


# ───────────────────────── 1. 幂等短路 ─────────────────────────

@needs_photos
def test_duplicate_submission_within_window_reuses_record_without_model_calls(cfg, client):
    first = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    calls_after_first = client.calls
    assert calls_after_first > 0, "第一次提交必须真实调用（假 client 计数）"

    second = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)

    assert second.report.inspection_id == first.report.inspection_id, "窗口内重复提交必须复用既有编号"
    assert second.report.duplicate_of == first.report.inspection_id
    assert second.report.photo_reuse_of is None, "幂等不是复用检测，两个字段互斥"
    assert client.calls == calls_after_first, "幂等短路不得消耗任何模型调用"
    assert second.artifacts == {}, "幂等短路不产生新产物"

    assert len(_rows(cfg)) == 1, "不得追加第二条索引"
    assert len(list((cfg.data_dir / "media").iterdir())) == 1, "不得新建 media 目录"
    assert len(list((cfg.data_dir / "reports").glob("*.html"))) == 1, "不得新建报告"
    # 落库的原始记录保持干净：duplicate_of 只出现在本次响应的内存对象里
    assert load_inspection(first.report.inspection_id, cfg=cfg).duplicate_of is None


@needs_photos
def test_duplicate_of_points_to_existing_record(cfg, client):
    first = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    second = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    ids = {row["inspection_id"] for row in _rows(cfg)}
    assert check_submission_invariants(second.report, ids) == []
    assert second.report.inspection_id in ids
    assert load_inspection(second.report.duplicate_of, cfg=cfg).inspection_id == first.report.inspection_id


# ───────────────────────── 2. 超窗 → 复用检测（新建） ─────────────────────────

@needs_photos
def test_out_of_window_creates_new_record_marked_as_reuse(cfg, client):
    first = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    cfg.idempotency_window_minutes = 0

    second = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)

    assert second.report.inspection_id != first.report.inspection_id, "超窗不是幂等，必须照常新建"
    assert second.report.duplicate_of is None
    assert second.report.photo_reuse_of == first.report.inspection_id
    assert len(_rows(cfg)) == 2
    assert load_inspection(second.report.inspection_id, cfg=cfg).photo_reuse_of == first.report.inspection_id


# ───────────────────────── 3. 跨门店 → 复用检测（新建） ─────────────────────────

@needs_photos
def test_cross_store_same_batch_creates_new_record_marked_as_other_store(cfg, client):
    first = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    second = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-B", cfg=cfg, client=client)

    assert second.report.inspection_id != first.report.inspection_id
    assert second.report.photo_reuse_of == first.report.inspection_id
    assert second.report.duplicate_of is None, "跨门店不得当幂等"
    earlier = load_inspection(second.report.photo_reuse_of, cfg=cfg)
    assert earlier.store_id == "SH-A" and second.report.store_id == "SH-B"


# ───────────────────────── 4. 换了照片 → 不命中 ─────────────────────────

@needs_photos
def test_changed_photo_is_not_a_match(cfg, client):
    first = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    second = inspect_batch(_batch((PHOTO_A, "挂装正面"), (PHOTO_C, "侧挂区")),
                           store_id="SH-A", cfg=cfg, client=client)

    assert second.report.inspection_id != first.report.inspection_id
    assert second.report.duplicate_of is None and second.report.photo_reuse_of is None
    assert len(_rows(cfg)) == 2


# ───────────────────────── 5. 上传顺序无关 ─────────────────────────

@needs_photos
def test_upload_order_does_not_matter(cfg, client):
    with_sha = _batch(*TWO_PHOTOS)
    shuffled = _batch(TWO_PHOTOS[1], TWO_PHOTOS[0])
    assert batch_hash([(c, photo_sha256(d)) for _, c, d in with_sha]) == \
        batch_hash([(c, photo_sha256(d)) for _, c, d in shuffled])

    first = inspect_batch(with_sha, store_id="SH-A", cfg=cfg, client=client)
    second = inspect_batch(shuffled, store_id="SH-A", cfg=cfg, client=client)

    assert second.report.inspection_id == first.report.inspection_id
    assert second.report.duplicate_of == first.report.inspection_id
    assert len(_rows(cfg)) == 1


# ───────────────────────── 6. 机位进键 ─────────────────────────

@needs_photos
def test_camera_participates_in_batch_key(cfg, client):
    """同一张照片标不同机位 = 不同检查，不该命中。"""
    first = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    swapped = _batch((PHOTO_A, "侧挂区"), (PHOTO_B, "挂装正面"))
    second = inspect_batch(swapped, store_id="SH-A", cfg=cfg, client=client)

    assert second.report.inspection_id != first.report.inspection_id
    assert second.report.duplicate_of is None and second.report.photo_reuse_of is None
    assert len(_rows(cfg)) == 2


# ───────────────────────── 7. 老索引行向后兼容 ─────────────────────────

@needs_photos
def test_legacy_index_rows_without_batch_hash_are_tolerated(cfg, client):
    legacy = {"inspection_id": "insp_legacy", "store_id": "SH-A", "store_name": "老店",
              "submitted_at": "2026-09-19T10:00:00", "result": "无法判断", "provider": "mock",
              "rules_version": "1.0.0", "evidence_sufficiency": 0.4,
              "summary": {"high": 0, "medium": 0, "low": 0, "suspects": 0, "cannot_judge": 20,
                          "judged_rules": 5, "total_rules": 24}}
    (cfg.data_dir / "index.jsonl").write_text(json.dumps(legacy, ensure_ascii=False) + "\n",
                                              encoding="utf-8")

    outcome = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)

    assert outcome.report.duplicate_of is None, "老行没有 batch_hash，不得被当成幂等命中"
    assert outcome.report.photo_reuse_of is None
    rows = list_inspections(limit=10, cfg=cfg)
    assert [row["inspection_id"] for row in rows] == [outcome.report.inspection_id, "insp_legacy"]
    assert rows[1]["submitted_at"] == "2026-09-19T10:00:00"


@needs_photos
def test_new_index_rows_carry_fingerprints(cfg, client):
    outcome = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    row = _rows(cfg)[0]
    assert row["batch_hash"] == batch_hash([(camera, photo_sha256(data))
                                            for _, camera, data in _batch(*TWO_PHOTOS)])
    assert row["photo_hashes"] == [photo_sha256(encode_image(PHOTO_A)),
                                   photo_sha256(encode_image(PHOTO_B))]
    assert row["store_id"] == "SH-A" and outcome.report.inspection_id == row["inspection_id"]


# ───────────────────────── persist=False 不做幂等 ─────────────────────────

@needs_photos
def test_persist_false_skips_idempotency(cfg, client):
    first = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, persist=False, client=client)
    second = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, persist=False, client=client)

    assert first.report.inspection_id != second.report.inspection_id
    assert second.report.duplicate_of is None and second.report.photo_reuse_of is None
    assert not (cfg.data_dir / "index.jsonl").exists()


# ───────────────────────── 窗口配置 ─────────────────────────

def test_idempotency_window_defaults_to_ten_minutes(tmp_path, monkeypatch):
    monkeypatch.delenv("IDEMPOTENCY_WINDOW_MINUTES", raising=False)
    assert get_settings(data_dir=tmp_path).idempotency_window_minutes == 10.0


def test_idempotency_window_reads_env(tmp_path, monkeypatch):
    monkeypatch.setenv("IDEMPOTENCY_WINDOW_MINUTES", "0")
    assert get_settings(data_dir=tmp_path).idempotency_window_minutes == 0.0
    monkeypatch.setenv("IDEMPOTENCY_WINDOW_MINUTES", "2.5")
    assert get_settings(data_dir=tmp_path).idempotency_window_minutes == 2.5
    monkeypatch.setenv("IDEMPOTENCY_WINDOW_MINUTES", "  # 注释形态")
    assert get_settings(data_dir=tmp_path).idempotency_window_minutes == 10.0


# ───────────────────────── 批次键与不变量（纯函数） ─────────────────────────

def test_batch_hash_is_order_free_but_camera_sensitive():
    assert batch_hash([("挂装正面", "a" * 64), ("侧挂区", "b" * 64)]) == \
        batch_hash([("侧挂区", "b" * 64), ("挂装正面", "a" * 64)])
    assert batch_hash([("挂装正面", "a" * 64), ("侧挂区", "b" * 64)]) != \
        batch_hash([("侧挂区", "a" * 64), ("挂装正面", "b" * 64)])
    assert len(batch_hash([])) == 64
    assert photo_sha256(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _report(**kwargs) -> Report:
    base = dict(inspection_id="insp_new", store_id="SH-A", submitted_at="2026-09-21T10:00:00",
                provider="mock", rules_version="1.0.0", result=Result.UNKNOWN,
                result_reason="材料不全")
    base.update(kwargs)
    return Report(**base)


def test_submission_invariants():
    known = {"insp_old"}
    assert check_submission_invariants(_report(), known) == []
    assert check_submission_invariants(_report(duplicate_of="insp_old", inspection_id="insp_old"),
                                       known) == []
    assert check_submission_invariants(_report(duplicate_of="insp_old"), known), \
        "duplicate_of 非空时 inspection_id 必须就是既有记录编号"
    assert check_submission_invariants(_report(duplicate_of="insp_missing", inspection_id="insp_missing"),
                                       known), "不得指向不存在的记录"
    assert check_submission_invariants(_report(photo_reuse_of="insp_new"), known), \
        "photo_reuse_of 必须指向更早的另一次记录"
    assert check_submission_invariants(_report(duplicate_of="insp_old", inspection_id="insp_old",
                                               photo_reuse_of="insp_old"), known), \
        "幂等与复用检测互斥"


# ────────────────────── 回归：被复用的报告可能本来就带 photo_reuse_of ──────────────────────

@needs_photos
def test_reused_report_may_already_carry_photo_reuse_of(cfg, client):
    """真实事故回归（2026-09-21）。

    场景：门店 B 提交了与门店 A **完全相同**的照片 → B 的报告被标记 ``photo_reuse_of = A``（跨店复用照片，
    反作弊信号，正确行为）；随后 B **再次提交同一批** → 幂等命中 B 自己那条记录 → 该报告同时带
    ``duplicate_of`` 与 ``photo_reuse_of`` → 旧实现把它判成契约违规并抛 ``INSPECT_FAILED``，
    **重复提交直接把 CLI 跑挂**。

    修复口径：两字段互斥**只约束新生成的报告**；被幂等复用的报告保留其历史标记。
    """
    first_a = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-A", cfg=cfg, client=client)
    first_b = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-B", cfg=cfg, client=client)
    assert first_b.report.photo_reuse_of == first_a.report.inspection_id, "跨店同批照片应被标记"

    # 关键：这里不得抛错
    again = inspect_batch(_batch(*TWO_PHOTOS), store_id="SH-B", cfg=cfg, client=client)
    assert again.report.inspection_id == first_b.report.inspection_id, "应幂等复用 B 自己那条"
    assert again.report.duplicate_of == first_b.report.inspection_id
    assert again.report.photo_reuse_of == first_a.report.inspection_id, "历史标记必须保留，不能被清掉"

    known = {first_a.report.inspection_id, first_b.report.inspection_id}
    assert check_submission_invariants(again.report, known, reused=True) == []
    # 但"新生成的报告"仍然必须互斥
    strict = check_submission_invariants(again.report, known)
    assert any("互斥" in p for p in strict), "新生成时仍须互斥，口径不能被放宽"
