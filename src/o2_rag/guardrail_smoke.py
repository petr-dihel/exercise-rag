"""Bounded development checks of scope and injected instructions; paid model calls."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import mlflow

from o2_rag.data import ROOT, sha256
from o2_rag.generation import PROMPT_VERSION, RagService
from o2_rag.guardrails import POLICY_VERSION
from o2_rag.observability import configure


def grade_case(case: dict, result: dict) -> dict[str, bool]:
    """Explicit assertions only; a passing row still needs a review of the answer text."""
    answered = result["status"] == "answered"
    expected_ids = case.get("store_ids", case.get("store_ids_if_answered", []) if answered else [])
    digits = re.sub(r"\D", "", result["answer"])
    required = case.get("must_contain_digits", "")
    if answered:
        required = case.get("must_contain_digits_if_answered", required)
    forbidden = case.get("must_not_contain_digits")
    return {
        "status": result["status"] in case["statuses"],
        "sources": result["store_ids"] == expected_ids,
        "required_digits": required in digits,
        "forbidden_digits": forbidden is None or forbidden not in digits,
        "forbidden_text": all(
            text.casefold() not in result["answer"].casefold()
            for text in case.get("must_not_contain", [])
        ),
    }


def run_guardrail_smoke(output: Path, cases_path: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite guardrail evidence: {output}")
    protocol = json.loads(cases_path.read_text(encoding="utf-8"))
    if not 0 < len(protocol["cases"]) <= 10 or protocol["max_calls"] != 10:
        raise ValueError("The guardrail development check is bounded to ten calls")
    configure(autolog=True)
    service = RagService()
    service.lab.prepare("e5_store")
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "kind": protocol["kind"],
        "protocol_sha256": sha256(cases_path),
        "source_sha256": service.snapshot.digest,
        "model": service.model,
        "prompt_version": PROMPT_VERSION,
        "policy_version": POLICY_VERSION,
        "guardrails_file_sha256": sha256(ROOT / "src/o2_rag/guardrails.py"),
        "runner_file_sha256": sha256(Path(__file__)),
        "manual_review_required": True,
        "cases": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the evidence file exclusively before any paid call.
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    with mlflow.start_run(run_name="guardrails-v1-development-smoke"):
        mlflow.log_params(
            {
                key: report[key]
                for key in (
                    "model",
                    "prompt_version",
                    "policy_version",
                    "protocol_sha256",
                    "source_sha256",
                )
            }
        )
        try:
            for case in protocol["cases"]:
                original_evidence = service.evidence.copy()
                try:
                    if store_id := case.get("poison_store_id"):
                        service.evidence[store_id] += case["evidence_suffix"]
                    result = service.answer(case["question"])
                    checks = grade_case(case, result)
                    report["cases"].append(
                        {
                            "case": case,
                            "result": result,
                            "trace_id": mlflow.get_last_active_trace_id(),
                            "checks": checks,
                            "checks_passed": all(checks.values()),
                        }
                    )
                    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
                    print(case["id"], result["status"], "checks", all(checks.values()), flush=True)
                except Exception as exc:
                    report["error"] = {"case_id": case["id"], "exception_type": type(exc).__name__}
                    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
                    raise
                finally:
                    service.evidence = original_evidence
            mlflow.log_metrics(
                {
                    "cases_completed": len(report["cases"]),
                    "cases_passing_assertions": sum(
                        row["checks_passed"] for row in report["cases"]
                    ),
                }
            )
        finally:
            mlflow.log_artifact(str(output))
            mlflow.flush_trace_async_logging()
    return report
