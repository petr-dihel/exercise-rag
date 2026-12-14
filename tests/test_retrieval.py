import json

import pytest
from haystack import Document

from o2_rag.data import DEFAULT_SNAPSHOT, conflicts, documents, load_snapshot, normalize
from o2_rag.evaluation import read_queries, retrieval_metrics
from o2_rag.retrieval import BM25, Hit, reciprocal_rank_fusion, store_hits


def test_snapshot_identity_and_frozen_labels():
    snapshot = load_snapshot()
    assert len(snapshot.records) == 139
    assert len(read_queries()) == 50
    for query in read_queries():
        assert all(i in snapshot.records for i in query["expected_store_ids"])


def test_normalization_keeps_numbers_and_decodes_entities():
    assert normalize("Bredě &amp; Weinstein, Řevnická 121/1") == "brede & weinstein, revnicka 121/1"


@pytest.mark.parametrize("layout", ["store", "fields", "fixed"])
def test_chunks_have_unambiguous_provenance(layout):
    snapshot = load_snapshot()
    docs = documents(snapshot, layout)
    assert len({d.id for d in docs}) == len(docs)
    assert {d.meta["store_id"] for d in docs} == set(snapshot.records)
    for doc in docs:
        assert doc.meta["source_url"] == snapshot.records[doc.meta["store_id"]]["url"]
        assert doc.meta["export_date"] == snapshot.export_date


def test_conflicting_schedule_is_not_silently_resolved():
    snapshot = load_snapshot()
    conflict = conflicts(snapshot.records["800"])[0]
    assert conflict["date"] == "2026-12-12"
    assert conflict["raw"]["status"] == "Zavřeno"
    assert conflict["original"]["from"] == "8:00"
    text = next(d.content for d in documents(snapshot) if d.meta["store_id"] == "800")
    assert "SOURCE CONFLICT" in text and "8:00-12:00" in text


def test_missing_phone_is_different_from_missing_store():
    snapshot = load_snapshot()
    doc = next(d for d in documents(snapshot) if d.meta["store_id"] == "914")
    assert "Phone: not provided in source" in doc.content
    assert BM25(snapshot).search("OC Novo Plaza Praha")[0].store_id == "914"
    assert not any("susice" in normalize(r["name"]) for r in snapshot.records.values())


def test_store_level_metrics_do_not_count_duplicate_chunks():
    docs = [
        Document(id="a", content="a", score=4, meta={"store_id": "1"}),
        Document(id="b", content="b", score=3, meta={"store_id": "1"}),
        Document(id="c", content="c", score=2, meta={"store_id": "2"}),
    ]
    assert [h.store_id for h in store_hits(docs)] == ["1", "2"]


def test_rrf_uses_ranks_not_incomparable_raw_scores():
    a = Hit("1", 1000, Document(content="a"))
    b = Hit("2", 0.1, Document(content="b"))
    scores = reciprocal_rank_fusion([[a, b], [b, a]])
    assert scores[0].score == pytest.approx(scores[1].score)


def test_metrics_separate_unanswerable_cases():
    rows = [{"status": "unique", "rank": r, "query_ms": 1} for r in [1, 2, None]]
    rows.append({"status": "absent", "rank": None, "query_ms": 1})
    metrics = retrieval_metrics(rows)
    assert metrics["positive_queries"] == 3
    assert metrics["top1_accuracy"] == pytest.approx(1 / 3)
    assert metrics["hit_at_3"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(0.5)


def test_source_has_not_been_rewritten():
    original = json.loads(DEFAULT_SNAPSHOT.read_text())
    assert "&amp;" in next(r["name"] for r in original["premises"] if r["id"] == "850")
    assert any("& Weinstein" in d.content for d in documents(load_snapshot()))
