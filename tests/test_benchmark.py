"""Presentation must preserve the meaning and provenance of recorded experiments."""

import json
import shutil

import pytest

from o2_rag.data import ROOT, load_snapshot


@pytest.fixture(scope="module")
def results():
    from o2_rag.benchmark import COHORTS, BenchmarkResults

    if not any((ROOT / "research/results" / name).exists() for _, name in COHORTS.values() if name):
        pytest.skip("Run make benchmark to enable checks against recorded rankings")

    return BenchmarkResults.load(load_snapshot())


def test_original_and_exploratory_metrics_keep_their_own_denominators(results):
    original = {row[0]: row for row in results.summary_rows("v1_test")}
    assert original["E5 · celá prodejna"][1:3] == ["20/20", "100.0 %"]
    assert original["BM25 · normalizovaný text"][1:3] == ["17/20", "85.0 %"]
    exploratory = {row[0]: row for row in results.summary_rows("v2_lexical")}
    assert exploratory["BM25 · název + fuzzy"][1:3] == ["38/40", "95.0 %"]
    assert "E5 · celá prodejna" not in exploratory


def test_failure_filter_does_not_count_absent_or_ambiguous_queries(results):
    rows = results.query_rows("v1_test", "bm25_norm_store", "failures")
    assert [row["id"] for row in rows] == ["t11", "t14", "t17"]
    assert results.query_rows("v1_test", "e5_store", "failures") == []
    assert len(results.query_rows("v1_test", "e5_store", "unscored")) == 5


def test_ambiguous_case_is_unscored_even_with_returned_candidates(results):
    table = results.query_table("v1_test", "e5_store", "unscored")
    assert len(table) == 5
    assert all(row[4] == "—" and row[5] == "Nehodnoceno" for row in table)
    text, candidates, comparison, raw = results.detail("v1_test", "e5_store", "t23")
    assert candidates
    assert "nejednoznačný" in text.lower()
    assert all(row[2] == "—" and row[3] == "Nehodnoceno" for row in comparison)
    assert raw["status"] == "ambiguous"


def test_empty_name_only_result_is_displayable(results):
    text, candidates, comparison, raw = results.detail("v2_lexical", "bm25_name_only", "d18")
    assert candidates == []
    assert raw["rank"] is None
    assert "žádného kandidáta" in text
    name_only = next(row for row in comparison if row[0] == "BM25 · pouze název")
    assert name_only[1] == "Žádný kandidát"
    assert name_only[3] == "Chyba v top-1"


def test_top_five_view_does_not_discard_recorded_expected_rank(results):
    text, candidates, _, raw = results.detail("v2_lexical", "bm25_name_boost", "d18")
    assert len(candidates) == 5
    assert raw["rank"] == 111
    assert "111" in text
    assert "Breda" in text


def test_same_query_compares_only_methods_from_selected_experiment(results):
    _, _, original, _ = results.detail("v1_test", "bm25_norm_store", "t11")
    assert len(original) == 6
    assert next(row for row in original if row[0] == "E5 · celá prodejna")[2:4] == [1, "Správně"]
    assert next(row for row in original if row[0] == "RRF · BM25 + E5")[2] == 17


def test_missing_artifact_is_not_silently_replaced_with_a_new_run(tmp_path):
    from o2_rag.benchmark import BenchmarkResults

    with pytest.raises(FileNotFoundError):
        BenchmarkResults.load(load_snapshot(), results_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_fresh_checkout_explains_how_to_prepare_charts(monkeypatch, tmp_path):
    import gradio as gr

    from o2_rag.benchmark import BenchmarkResults
    from o2_rag.benchmark_ui import build_benchmark_tab

    load = BenchmarkResults.load
    monkeypatch.setattr(BenchmarkResults, "load", lambda snapshot: load(snapshot, tmp_path))
    with gr.Blocks() as app:
        build_benchmark_tab(load_snapshot())
    messages = [block.value for block in app.blocks.values() if isinstance(block, gr.Markdown)]
    assert any("make benchmark" in message and "make app" in message for message in messages)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mismatch", ["corpus", "questions", "mixed_versions"])
def test_mismatched_provenance_is_rejected_before_display(tmp_path, results, mismatch):
    from o2_rag.benchmark import LEGACY_QUERY_DIGEST, BenchmarkResults
    from o2_rag.evaluation import QUERY_DIGEST

    for name in ["dev-v1.json", "test-v1.json", "lexical-v2-diagnostic.json"]:
        shutil.copyfile(ROOT / "research/results" / name, tmp_path / name)
    path = tmp_path / "test-v1.json"
    data = json.loads(path.read_text())
    if mismatch == "corpus":
        data["source"]["sha256"] = "different-corpus"
    elif mismatch == "questions":
        data["query_sha256"] = "different-queries"
    else:
        versions = {LEGACY_QUERY_DIGEST, QUERY_DIGEST}
        data["query_sha256"] = (versions - {data["query_sha256"]}).pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance"):
        BenchmarkResults.load(load_snapshot(), results_dir=tmp_path)


def test_filter_changes_keep_selection_outside_dynamic_dropdown_validation(results):
    import gradio as gr

    from o2_rag.benchmark_ui import build_benchmark_tab

    with gr.Blocks() as app:
        build_benchmark_tab(load_snapshot())
    cohort_fn = next(fn for fn in app.fns.values() if fn.fn.__name__ == "change_cohort")
    filter_fn = next(fn for fn in app.fns.values() if fn.fn.__name__ == "method_view")
    question_fn = next(fn for fn in app.fns.values() if fn.fn.__name__ == "change_question")

    # Old dropdown values must not undergo validation against newly filtered choices.
    selection_state = filter_fn.inputs[-1]
    assert isinstance(selection_state, gr.State)
    assert filter_fn.outputs[-1] is selection_state
    assert question_fn.outputs[-1] is selection_state

    cohort = cohort_fn.fn("v2_lexical")
    assert cohort[-2] == "d01"
    first = filter_fn.fn("v2_lexical", "bm25_name_boost_fuzzy", "failures", "d01")
    repeated = filter_fn.fn("v2_lexical", "bm25_name_boost_fuzzy", "failures", first[-1])
    assert first[2].value == repeated[2].value == "d12"
    assert first[-1] == repeated[-1] == "d12"

    selected = question_fn.fn("v2_lexical", "bm25_name_boost_fuzzy", "t17")
    changed = filter_fn.fn("v2_lexical", "bm25_name_boost_fuzzy", "all", selected[-1])
    assert changed[2].value == changed[-1] == "t17"
    empty = filter_fn.fn("v1_test", "e5_store", "failures", "t17")
    assert empty[2].value is None and empty[-1] is None
    assert empty[2].interactive is False
    restored = filter_fn.fn("v1_test", "bm25_norm_store", "failures", empty[-1])
    assert restored[2].value == restored[-1] == "t11"


def test_combined_view_uses_identical_questions_and_counts_each_baseline_once(results):
    import statistics

    methods = results.methods("all_seen")
    assert len(methods) == 9
    assert methods[:2] == ["e5_store", "bm25_name_boost_fuzzy"]
    expected_ids = {row["id"] for row in results.query_rows("v2_lexical", "bm25_name_only")}
    for method in methods:
        rows = results.query_rows("all_seen", method)
        assert len(rows) == 50
        assert {row["id"] for row in rows} == expected_ids
    report = results.reports["all_seen"]["variants"]
    assert report["e5_store"]["metrics"]["top1_correct"] == 40
    assert report["bm25_name_boost_fuzzy"]["metrics"]["top1_correct"] == 38
    assert report["bm25_norm_store"]["metrics"]["positive_queries"] == 40
    timings = [
        row["query_ms"]
        for cohort in ("v1_dev", "v1_test")
        for row in results.query_rows(cohort, "bm25_norm_store")
    ]
    assert report["bm25_norm_store"]["metrics"]["median_query_ms"] == statistics.median(timings)
    assert report["bm25_norm_store"]["artifacts"] == [
        "research/results/dev-v1.json",
        "research/results/test-v1.json",
    ]
    assert "známé otázky" in results.intro("all_seen")


def test_combined_view_rejects_different_question_labels(tmp_path, results):
    from o2_rag.benchmark import BenchmarkResults

    for name in ["dev-v1.json", "test-v1.json", "lexical-v2-diagnostic.json"]:
        shutil.copyfile(ROOT / "research/results" / name, tmp_path / name)
    path = tmp_path / "lexical-v2-diagnostic.json"
    data = json.loads(path.read_text())
    for variant in data["variants"].values():
        variant["queries"][0]["query"] = "A different question with the same ID"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="identical query IDs and labels"):
        BenchmarkResults.load(load_snapshot(), results_dir=tmp_path)


def test_category_map_counts_only_positive_cases_and_shows_denominators(results):
    from o2_rag.benchmark_plots import category_counts

    categories, matrix = category_counts(results, "all_seen")
    methods = results.methods("all_seen")
    column = categories.index("inflection")
    assert matrix[methods.index("e5_store")][column] == (8, 8)
    assert matrix[methods.index("bm25_name_boost_fuzzy")][column] == (6, 8)
    assert all(sum(total for _, total in row) == 40 for row in matrix)


def test_presentation_export_contains_figures_and_provenance(results, tmp_path):
    from zipfile import ZipFile

    from PIL import Image

    from o2_rag.benchmark_plots import export_charts

    overview, categories, archive = export_charts(results, "all_seen", tmp_path)
    for file in (overview, categories):
        with Image.open(file) as img:
            assert img.width >= 2000 and img.height >= 1000
    with ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {
            "presnost-a-rychlost.png",
            "presnost-a-rychlost.svg",
            "typy-dotazu.png",
            "typy-dotazu.svg",
            "CTETE-ME.txt",
            "provenance.json",
        }
        provenance = json.loads(bundle.read("provenance.json"))
        assert len(provenance["method_artifacts"]) == 9
        assert "historických" in bundle.read("CTETE-ME.txt").decode()
