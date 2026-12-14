"""Presentation charts from recorded measurements, with self-contained exports."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from zipfile import ZIP_DEFLATED, ZipFile

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from o2_rag.benchmark import COHORTS, METHODS, BenchmarkResults

# Matplotlib rendering is serialized; no pyplot global figure registry is used.
RENDER_LOCK = Lock()
BG, TEXT, MUTED, GRID = "#111b2d", "#f1f5fb", "#a8b8cf", "#2d3b52"
COLORS = {"lexical": "#6aa8ff", "dense": "#43d9bd", "hybrid": "#b59aff"}
CATEGORIES = {
    "exact_name": "Přesný\nnázev",
    "inflection": "Skloňování",
    "no_accents": "Bez\ndiakritiky",
    "typo": "Překlepy",
    "english": "Angličtina",
    "address": "Adresa",
    "duplicate_brand": "Stejný název\ncentra",
    "html_entity": "HTML\nentita",
    "missing_phone": "Chybějící\ntelefon",
    "conflicting_hours": "Rozpor\nv hodinách",
}


def method_color(method: str) -> str:
    family = "dense" if method == "e5_store" else "hybrid" if method == "rrf_store" else "lexical"
    return COLORS[family]


def short_label(method: str) -> str:
    return METHODS[method][0].replace("BM25 · ", "BM25 / ").replace("RRF · ", "RRF / ")


def category_counts(results: BenchmarkResults, cohort: str) -> tuple[list[str], list[list[tuple]]]:
    methods = results.methods(cohort)
    present = {
        row["category"]
        for row in results.query_rows(cohort, methods[0])
        if row["status"] == "unique"
    }
    categories = [key for key in CATEGORIES if key in present]
    matrix = []
    for method in methods:
        rows = results.query_rows(cohort, method)
        matrix.append(
            [
                (
                    sum(
                        row["rank"] == 1
                        for row in rows
                        if row["status"] == "unique" and row["category"] == category
                    ),
                    sum(row["status"] == "unique" and row["category"] == category for row in rows),
                )
                for category in categories
            ]
        )
    return categories, matrix


def chart_context(results: BenchmarkResults, cohort: str) -> tuple[str, str]:
    metrics = results.reports[cohort]["variants"][results.methods(cohort)[0]]["metrics"]
    subtitle = f"{COHORTS[cohort][0]}  •  {metrics['positive_queries']} hodnocených dotazů"
    caveat = "Malá sada vytvořená asistentem; dnes již známé otázky. Měří nalezení prodejny, ne kvalitu odpovědi."
    return subtitle, caveat


def style_axes(ax):
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.7)


def comparison_figure(results: BenchmarkResults, cohort: str) -> Figure:
    methods = results.methods(cohort)
    metrics = [results.reports[cohort]["variants"][method]["metrics"] for method in methods]
    subtitle, caveat = chart_context(results, cohort)
    fig = Figure(figsize=(14, 7.3), dpi=140, facecolor=BG)
    fig.text(0.035, 0.94, "Přesnost a rychlost vyhledávání", color=TEXT, size=21, weight="bold")
    fig.text(0.035, 0.895, subtitle, color=MUTED, size=11)
    left, right = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.245, right=0.955, bottom=0.2, top=0.79, wspace=0.2)
    positions = list(range(len(methods)))
    colors = [method_color(method) for method in methods]
    for ax in (left, right):
        style_axes(ax)
    left.barh(positions, [m["top1_accuracy"] * 100 for m in metrics], height=0.52, color=colors)
    left.set_yticks(positions, [short_label(method) for method in methods], color=TEXT, size=11)
    left.invert_yaxis()
    left.set_xlim(0, 115)
    left.set_xticks([0, 25, 50, 75, 100])
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.set_title("SPRÁVNÁ PRODEJNA NA 1. MÍSTĚ  ↑", color=TEXT, size=11, loc="left", pad=22)
    for index, m in enumerate(metrics):
        left.text(
            m["top1_accuracy"] * 100 + 2,
            index,
            f"{m['top1_correct']}/{m['positive_queries']}",
            color=TEXT,
            va="center",
            size=10,
            weight="bold",
        )
    timings = [m["median_query_ms"] for m in metrics]
    right.barh(positions, timings, height=0.52, color=colors)
    right.set_xlim(0, max(timings) * 1.25)
    right.set_xlabel("Medián času dotazu [ms] · méně je lépe", color=MUTED, size=10, labelpad=12)
    right.set_title("ČAS HLEDÁNÍ  ↓", color=TEXT, size=11, loc="left", pad=22)
    for index, value in enumerate(timings):
        right.text(
            value + max(timings) * 0.025, index, f"{value:.1f}", color=TEXT, va="center", size=10
        )
    fig.text(0.035, 0.12, "● BM25 / slova", color=COLORS["lexical"], size=11)
    fig.text(0.27, 0.12, "● E5 / význam", color=COLORS["dense"], size=11)
    fig.text(0.48, 0.12, "● RRF / kombinace", color=COLORS["hybrid"], size=11)
    fig.text(0.035, 0.075, caveat, color=MUTED, size=9)
    timing_note = (
        "Časy z různých historických běhů; orientační srovnání."
        if cohort == "all_seen"
        else "Časy z vybraného historického měření."
    )
    fig.text(
        0.035,
        0.044,
        f"{timing_note} Po zahřátí, bez načítání modelu a indexace; bez zátěžového testu.",
        color=MUTED,
        size=9,
    )
    return fig


def category_figure(results: BenchmarkResults, cohort: str) -> Figure:
    methods = results.methods(cohort)
    categories, counts = category_counts(results, cohort)
    subtitle, caveat = chart_context(results, cohort)
    values = [[correct / total for correct, total in row] for row in counts]
    fig = Figure(figsize=(14, 7.5), dpi=140, facecolor=BG)
    fig.text(
        0.035, 0.94, "Které typy dotazů dělají metodám potíže?", color=TEXT, size=21, weight="bold"
    )
    fig.text(0.035, 0.895, subtitle, color=MUTED, size=11)
    ax = fig.subplots()
    fig.subplots_adjust(left=0.245, right=0.965, bottom=0.26, top=0.81)
    cmap = LinearSegmentedColormap.from_list(
        "retrieval", ["#a95435", "#71533f", "#153b42", "#197c76"]
    )
    ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(
        range(len(categories)), [CATEGORIES[key] for key in categories], color=TEXT, size=10
    )
    ax.set_yticks(
        range(len(methods)), [short_label(method) for method in methods], color=TEXT, size=11
    )
    ax.tick_params(length=0, pad=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(counts):
        for j, (correct, total) in enumerate(row):
            ax.text(
                j,
                i,
                f"{correct}/{total}",
                ha="center",
                va="center",
                color=TEXT,
                weight="bold",
                size=11,
            )
    fig.text(
        0.035,
        0.13,
        "V buňce: správně / hodnoceno. Zelená = vyšší úspěšnost, oranžová = více chyb.",
        color=TEXT,
        size=11,
    )
    fig.text(
        0.035,
        0.08,
        "Některé kategorie mají jen 1–2 dotazy; nejde o spolehlivý odhad úspěšnosti pro celý typ dotazů.",
        color=MUTED,
        size=9,
    )
    fig.text(0.035, 0.045, caveat, color=MUTED, size=9)
    return fig


def export_charts(results: BenchmarkResults, cohort: str, directory: Path) -> tuple[str, str, str]:
    """Export both charts as PNG/SVG and bundle the evidence needed to interpret them."""
    folder = directory / cohort
    with RENDER_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        for name, builder in (
            ("presnost-a-rychlost", comparison_figure),
            ("typy-dotazu", category_figure),
        ):
            fig = builder(results, cohort)
            for extension in ("png", "svg"):
                fig.savefig(folder / f"{name}.{extension}", dpi=180, facecolor=BG)
            fig.clear()
        (folder / "provenance.json").write_text(
            json.dumps(results.provenance(cohort), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (folder / "CTETE-ME.txt").write_text(
            f"{COHORTS[cohort][0]}\n\n{results.intro(cohort)}\n\n"
            "Grafy vycházejí z uložených měření, nikoli nového experimentu. "
            "Přesnost nezahrnuje nejednoznačné a chybějící prodejny. "
            "RRF zde kombinuje původní normalizovaný BM25 s E5; nový hybrid "
            "s fuzzy BM25 zatím nebyl změřen.\n",
            encoding="utf-8",
        )
        archive = folder / "porovnani-retrievalu.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for path in sorted(folder.iterdir()):
                if path.suffix in {".png", ".svg", ".json", ".txt"}:
                    bundle.write(path, arcname=path.name)
    return str(folder / "presnost-a-rychlost.png"), str(folder / "typy-dotazu.png"), str(archive)
