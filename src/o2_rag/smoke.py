"""Five bounded live answer checks, separate from held-out retrieval evaluation."""

import json
from datetime import UTC, datetime
from pathlib import Path

import mlflow

from o2_rag.generation import RagService
from o2_rag.observability import configure

CASES = [
    {
        "id": "phone",
        "question": "Jaký je telefon na O2 Metropole Zličín?",
        "status": "answered",
        "store_ids": ["734"],
    },
    {
        "id": "missing",
        "question": "Jaké je telefonní číslo O2 Novo Plaza Praha?",
        "status": "missing_data",
        "store_ids": ["914"],
    },
    {
        "id": "absent",
        "question": "Jaký je telefon na prodejnu O2 v Sušici na Hrádecké 1310?",
        "status": "not_found",
        "store_ids": [],
    },
    {"id": "ambiguous", "question": "O2 Futurum telefon", "status": "ambiguous", "store_ids": None},
    {
        "id": "conflict",
        "question": "Má O2 Brandýs nad Labem otevřeno 12. 12. 2026?",
        "status": "conflict",
        "store_ids": ["800"],
    },
]


def run_smoke(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite answer evidence: {output}")
    configure(autolog=True)
    service = RagService()
    service.lab.prepare("e5_store")  # Keep startup separate from interactive response latency.
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "kind": "five_development_smoke_cases_not_a_held_out_answer_benchmark",
        "source_sha256": service.snapshot.digest,
        "cases": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        try:
            answer = service.answer(case["question"])
        except Exception as exc:
            report["error"] = {"case_id": case["id"], "exception_type": type(exc).__name__}
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            raise
        row = {
            "case": case,
            "result": answer,
            "expected_status_matches": answer["status"] == case["status"],
            "expected_sources_match": case["store_ids"] is None
            or answer["store_ids"] == case["store_ids"],
        }
        report["cases"].append(row)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(case["id"], answer["status"], "sources", answer["store_ids"], flush=True)
    with mlflow.start_run(run_name="generation-v1-smoke"):
        mlflow.log_params({"model": service.model, "source_sha256": service.snapshot.digest})
        mlflow.log_artifact(str(output))
    mlflow.flush_trace_async_logging()
    return report
