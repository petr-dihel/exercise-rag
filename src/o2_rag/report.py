"""Write a Markdown summary of the locally measured retrieval rankings."""

from o2_rag.benchmark import BenchmarkResults
from o2_rag.data import ROOT, load_snapshot


def write_report() -> None:
    try:
        results = BenchmarkResults.load(load_snapshot())
    except FileNotFoundError as exc:
        raise SystemExit("Run make model and make benchmark to prepare the results.") from exc

    lines = [
        "# Retrieval results",
        "",
        (
            "Nine methods share the same 50 known queries. Accuracy, Hit@3 and MRR cover the "
            "40 queries with one expected store. Timings include all queries from separate runs."
        ),
        "",
        "| Method | Correct / scored | Top-1 | Hit@3 | MRR | Median (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results.summary_rows("all_seen"):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    destination = ROOT / "outputs/retrieval.md"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {destination.relative_to(ROOT)}")
