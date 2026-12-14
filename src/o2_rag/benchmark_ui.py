"""Gradio presentation tab backed only by preserved retrieval artifacts."""

from functools import lru_cache
from pathlib import Path
from tempfile import mkdtemp

import gradio as gr

from o2_rag.benchmark import COHORTS, FILTERS, METHODS, BenchmarkResults
from o2_rag.benchmark_plots import export_charts
from o2_rag.data import ROOT, Snapshot


def build_benchmark_tab(snapshot: Snapshot) -> None:
    with gr.Tab("Výsledky retrievalu"):
        try:
            results = BenchmarkResults.load(snapshot)
        except FileNotFoundError:
            gr.Markdown(
                "## Připravte výsledky vyhledávání\n"
                "V kořenové složce projektu spusťte `make model` a potom `make benchmark`. "
                "Po dokončení aplikaci restartujte příkazem `make app`. "
                "Porovnání běží lokálně bez klíče OpenAI. Ostatní záložky můžete používat hned."
            )
            return
        except (OSError, ValueError, KeyError):
            gr.Markdown(
                "**Výsledky nelze načíst.** Zkontrolujte soubory v `research/results/` "
                "a shodu zdrojového snapshotu a otázek. Ostatní záložky můžete dál používat."
            )
            return

        gr.Markdown(
            "## Jak si vedou jednotlivé metody?\n"
            "Začněte společným přehledem. Potom rozbalte typy dotazů nebo konkrétní chybu. "
            "BM25 hledá shodu slov, E5 významovou podobnost a RRF kombinuje jejich pořadí."
        )
        initial_cohort, initial_method = "all_seen", "e5_store"
        (ROOT / "outputs").mkdir(exist_ok=True)
        chart_directory = Path(mkdtemp(prefix="retrieval-plots-", dir=ROOT / "outputs"))

        @lru_cache(maxsize=len(COHORTS))
        def chart_view(cohort):
            return export_charts(results, cohort, chart_directory)

        initial_charts = chart_view(initial_cohort)

        def choices(cohort):
            return [(METHODS[key][0], key) for key in results.methods(cohort)]

        def method_view(cohort, method, filter_key, current_query=None):
            rows = results.query_rows(cohort, method, filter_key)
            query_choices = [(f"{row['id']} · {row['query']}", row["id"]) for row in rows]
            query_ids = {row["id"] for row in rows}
            selected = (
                current_query if current_query in query_ids else (rows[0]["id"] if rows else None)
            )
            return (
                results.method_notes(cohort, method),
                results.query_table(cohort, method, filter_key),
                gr.Dropdown(choices=query_choices, value=selected, interactive=bool(rows)),
                *results.detail(cohort, method, selected),
                selected,
            )

        initial_rows = results.query_rows(initial_cohort, initial_method)
        initial_query = initial_rows[0]["id"]
        selected_query = gr.State(initial_query)
        initial = (
            results.method_notes(initial_cohort, initial_method),
            results.query_table(initial_cohort, initial_method, "all"),
            [(f"{row['id']} · {row['query']}", row["id"]) for row in initial_rows],
            *results.detail(initial_cohort, initial_method, initial_query),
        )
        cohort = gr.Dropdown(
            [(label, key) for key, (label, _) in COHORTS.items()],
            value=initial_cohort,
            label="Co chcete porovnat?",
            filterable=False,
        )
        intro = gr.Markdown(results.intro(initial_cohort))
        overview_chart = gr.Image(
            initial_charts[0],
            label="1 · Přesnost a rychlost",
            show_label=False,
            interactive=False,
            buttons=["download", "fullscreen"],
            alt_text="Graf Top-1 přesnosti a mediánu času pro metody ve vybraném porovnání. Přesné hodnoty jsou v tabulce pod grafem.",
        )
        download = gr.DownloadButton("Stáhnout grafy · PNG + SVG", value=initial_charts[2])
        with gr.Accordion("Přesné výsledky v tabulce · Top-1, Hit@3, MRR a čas", open=False):
            summary = gr.Dataframe(
                results.summary_rows(initial_cohort),
                headers=["Metoda", "Správně / hodnoceno", "Top-1", "Hit@3", "MRR", "Medián [ms]"],
                datatype=["str", "str", "str", "str", "number", "number"],
                interactive=False,
                wrap=True,
                label="Výsledky metod ve vybraném porovnání",
                max_height=450,
            )
        with gr.Accordion("2 · Kde metody chybují? Mapa podle typu dotazu", open=False):
            category_chart = gr.Image(
                initial_charts[1],
                label="Správně / hodnoceno v každé kategorii",
                show_label=False,
                interactive=False,
                buttons=["download", "fullscreen"],
                alt_text="Mapa Top-1 úspěšnosti podle kategorií dotazů; každá buňka uvádí počet správných výsledků a počet hodnocených dotazů.",
            )
        gr.Markdown(
            "**Top-1:** správná prodejna na prvním místě. **Hit@3:** mezi prvními třemi. "
            "**MRR:** průměr převráceného pořadí (1. místo = 1, 2. = 0,5). "
            "Přesnost počítá pouze jednoznačné dotazy. Medián času zahrnuje všechny dotazy "
            "daného měření po zahřátí, bez načítání modelu a tvorby indexu; nejde o zátěžový test."
        )
        gr.Markdown("### 3 · Prozkoumejte konkrétní metodu a její chyby")
        with gr.Row():
            method = gr.Dropdown(
                choices(initial_cohort),
                value=initial_method,
                label="Metoda podrobně",
                filterable=False,
            )
            query_filter = gr.Dropdown(
                [(label, key) for key, label in FILTERS.items()],
                value="all",
                label="Zobrazit dotazy",
                filterable=False,
            )
        notes = gr.Markdown(initial[0])
        queries = gr.Dataframe(
            initial[1],
            headers=[
                "ID",
                "Dotaz",
                "Očekávaná ID",
                "První ID",
                "Pořadí správné",
                "Výsledek",
                "Kategorie",
            ],
            datatype="str",
            interactive=False,
            wrap=True,
            max_height=330,
            column_widths=[65, 330, 100, 100, 120, 120, 130],
            label="Jednotlivé dotazy podle zvoleného filtru",
        )
        question = gr.Dropdown(
            choices=initial[2],
            value=initial_query,
            label="Detail dotazu · vyberte otázku ze seznamu",
            filterable=True,
        )
        detail = gr.Markdown(initial[3])
        ranking = gr.Dataframe(
            initial[4],
            headers=["Pořadí", "ID", "Vrácená prodejna", "Skóre", "Očekávaná"],
            datatype=["number", "str", "str", "number", "str"],
            interactive=False,
            wrap=True,
            label="Prvních pět kandidátů vybrané metody",
        )
        comparison = gr.Dataframe(
            initial[5],
            headers=["Metoda", "První vrácená prodejna", "Pořadí správné", "Výsledek"],
            datatype="str",
            interactive=False,
            wrap=True,
            label="Stejná otázka napříč metodami tohoto měření",
        )
        with gr.Accordion("Uložený záznam dotazu a diagnostika skóre", open=False):
            raw = gr.JSON(initial[6], label="Původní výsledek")
        with gr.Accordion("Původ měření a reprodukovatelnost", open=False):
            provenance = gr.JSON(
                results.provenance(initial_cohort), label="Verze, hashe a zdroj výsledků"
            )
        gr.Markdown(
            "**Jak porovnat chyby metod**\n\nPonechte „Všechny metody“, vyberte normalizovaný BM25 "
            "a filtr chyb. Na otázce t11 o Auparku porovnejte E5 a původní RRF. "
            "U fuzzy BM25 pak d12 / t17 ukazují záměnu města za ulici. "
            "Zobrazené RRF kombinuje původní BM25 s E5. Hybrid s fuzzy BM25 zatím nebyl změřen. "
            "Prohlížení nevolá API ani znovu nespouští vyhledávání."
        )

        method_outputs = [
            notes,
            queries,
            question,
            detail,
            ranking,
            comparison,
            raw,
            selected_query,
        ]

        def change_cohort(selected):
            selected_method = "bm25_name_boost_fuzzy" if selected == "v2_lexical" else "e5_store"
            return (
                results.intro(selected),
                results.summary_rows(selected),
                *chart_view(selected),
                gr.Dropdown(choices=choices(selected), value=selected_method),
                gr.Dropdown(choices=[(label, key) for key, label in FILTERS.items()], value="all"),
                *method_view(selected, selected_method, "all"),
                results.provenance(selected),
            )

        # Input fires for user edits only; programmatic updates do not reset dependent selectors.
        cohort.input(
            change_cohort,
            cohort,
            [
                intro,
                summary,
                overview_chart,
                category_chart,
                download,
                method,
                query_filter,
                *method_outputs,
                provenance,
            ],
            queue=False,
        )
        for control in (method, query_filter):
            control.input(
                method_view,
                [cohort, method, query_filter, selected_query],
                method_outputs,
                queue=False,
            )

        def change_question(cohort, method, query_id):
            return (*results.detail(cohort, method, query_id), query_id)

        # Keep the query in session state: queued filter events can carry a dropdown
        # value that is no longer in its newly narrowed choices.
        question.input(
            change_question,
            [cohort, method, question],
            [detail, ranking, comparison, raw, selected_query],
            queue=False,
        )
