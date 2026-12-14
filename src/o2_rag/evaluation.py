"""Reproducible retrieval experiments; no LLM calls and no automatic answer claims."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from o2_rag.data import ROOT, audit, load_snapshot, sha256
from o2_rag.retrieval import MODEL, REVISION, VARIANTS, RetrievalLab

QUERY_PATH = ROOT / "tests/fixtures/queries-v1.json"
QUERY_DIGEST = "bf8d442c3abdfec70813bef7021906130c4456ff9f898a0cd75ddb9a30ab7775"


def read_queries(path: Path = QUERY_PATH) -> list[dict]:
    queries = json.loads(path.read_text(encoding="utf-8"))
    if path == QUERY_PATH and sha256(path) != QUERY_DIGEST:
        raise ValueError("Frozen query file changed; create a new protocol/evaluation version.")
    ids = [q["id"] for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate query IDs")
    targets = {
        s: {i for q in queries if q["split"] == s for i in q["expected_store_ids"]}
        for s in ("dev", "test")
    }
    if targets["dev"] & targets["test"]:
        raise ValueError("Positive target store leakage across splits")
    return queries


def retrieval_metrics(rows: list[dict]) -> dict:
    positives = [r for r in rows if r["status"] == "unique"]
    ranks = [r["rank"] for r in positives]
    count = len(positives)
    return {
        "queries": len(rows),
        "positive_queries": count,
        "top1_correct": sum(rank == 1 for rank in ranks),
        "top1_accuracy": sum(rank == 1 for rank in ranks) / count if count else 0,
        "hit_at_3": sum(rank is not None and rank <= 3 for rank in ranks) / count if count else 0,
        "mrr": sum(1 / rank if rank else 0 for rank in ranks) / count if count else 0,
        "median_query_ms": statistics.median(r["query_ms"] for r in rows) if rows else 0,
        "nonunique_queries": len(rows) - count,
    }


def run_experiment(split: str, output: Path, variants: tuple[str, ...] = VARIANTS) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite experiment evidence: {output}")
    snapshot = load_snapshot()
    queries = [q for q in read_queries() if q["split"] == split]
    for q in queries:
        if any(s not in snapshot.records for s in q["expected_store_ids"]):
            raise ValueError(f"Invalid label: {q['id']}")
    lab = RetrievalLab(snapshot)
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "split": split,
        "source": audit(snapshot),
        "query_sha256": sha256(QUERY_PATH),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("haystack-ai", "sentence-transformers", "torch", "mlflow", "gradio")
        },
        "embedding_model": MODEL,
        "embedding_revision": REVISION,
        "cpu_threads": 4,
        "variants": {},
    }
    for variant in variants:
        lab.prepare(variant)
        lab.search("O2 store", variant)  # untimed warmup, not an evaluation query
        rows = []
        for query in queries:
            start = time.perf_counter()
            hits = lab.search(query["query"], variant)
            elapsed = (time.perf_counter() - start) * 1000
            rank = next(
                (i for i, h in enumerate(hits, 1) if h.store_id in query["expected_store_ids"]),
                None,
            )
            rows.append(
                {**query, "rank": rank, "query_ms": elapsed, "ranking": [h.summary() for h in hits]}
            )
        report["variants"][variant] = {
            "setup_seconds": lab.setup_seconds[variant],
            "metrics": retrieval_metrics(rows),
            "queries": rows,
        }
        print(variant, json.dumps(report["variants"][variant]["metrics"]), flush=True)
    if "e5_store" in lab.engines:
        engine = lab.engines["e5_store"]
        report["dense_setup"] = {
            "startup_seconds": engine.startup_seconds,
            "document_embedding_seconds": engine.index_seconds,
            "tokens": engine.token_stats,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def log_experiment(path: Path) -> str:
    """Record already-measured results, keeping logging out of timing measurements."""
    import mlflow

    from o2_rag.observability import configure

    configure()
    report = json.loads(path.read_text(encoding="utf-8"))
    with mlflow.start_run(run_name=f"retrieval-v1-{report['split']}") as parent:
        mlflow.log_params(
            {
                "source_sha256": report["source"]["sha256"],
                "query_sha256": report["query_sha256"],
                "embedding_revision": report["embedding_revision"],
                "split": report["split"],
            }
        )
        mlflow.log_artifact(str(path))
        for variant, data in report["variants"].items():
            with mlflow.start_run(run_name=variant, nested=True):
                mlflow.log_params({"variant": variant, "split": report["split"]})
                mlflow.log_metrics(data["metrics"])
        return parent.info.run_id


def run_lexical_diagnostic(output: Path) -> dict:
    """Explore the already-seen v1 cases without claiming a fresh held-out evaluation."""
    from o2_rag.lexical import LEXICAL_VARIANTS

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite experiment evidence: {output}")
    snapshot = load_snapshot()
    lab = RetrievalLab(snapshot)
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "exploratory_seen_v1_cases_not_new_held_out_evidence",
        "source_sha256": snapshot.digest,
        "query_sha256": sha256(QUERY_PATH),
        "implementation_sha256": sha256(ROOT / "src/o2_rag/lexical.py"),
        "packages": {p: importlib.metadata.version(p) for p in ("haystack-ai", "rapidfuzz")},
        "variants": {},
    }
    for variant in ("bm25_norm_store", *LEXICAL_VARIANTS):
        lab.prepare(variant)
        lab.search("Breda Opava", variant)
        rows = []
        for query in read_queries():
            start = time.perf_counter()
            hits = lab.search(query["query"], variant)
            elapsed = (time.perf_counter() - start) * 1000
            rank = next(
                (i for i, h in enumerate(hits, 1) if h.store_id in query["expected_store_ids"]),
                None,
            )
            rows.append(
                {
                    **query,
                    "rank": rank,
                    "query_ms": elapsed,
                    "candidates_top5": [h.summary() for h in hits[:5]],
                    "expected_candidate": hits[rank - 1].summary() if rank else None,
                }
            )
        report["variants"][variant] = {"metrics": retrieval_metrics(rows), "queries": rows}
        print(variant, json.dumps(report["variants"][variant]["metrics"]), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
