"""Read-only presentation of frozen retrieval measurements; no inference calls."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from o2_rag.data import ROOT, Snapshot, sha256
from o2_rag.evaluation import QUERY_DIGEST, QUERY_PATH, retrieval_metrics

# Earlier v1 runs differ only in the category name of unscored cases d21 and d22.
LEGACY_QUERY_DIGEST = "4c2ca6ba2d37094d9fd5db55efc16b2bc164a8ee3563965aa5d4f5d5dfc11a3d"

COHORTS = {
    "all_seen": ("Všechny metody · stejných 50 otázek", None),
    "v1_test": ("Původní test · 25 otázek · BM25, E5 a RRF", "test-v1.json"),
    "v1_dev": ("Původní vývoj · 25 otázek · BM25, E5 a RRF", "dev-v1.json"),
    "v2_lexical": ("Ladění BM25 · 50 známých otázek · pouze BM25", "lexical-v2-diagnostic.json"),
}
FILTERS = {
    "all": "Všechny dotazy",
    "failures": "Chyby v top-1",
    "correct": "Správně v top-1",
    "unscored": "Nejednoznačné a chybějící prodejny",
}
METHODS = {
    "bm25_raw_store": (
        "BM25 · původní text",
        "Hledá shodu slov v celém záznamu; vzácné výrazy mají větší váhu.",
        (
            "Základ bez jazykového zpracování. Skloňování a diakritika mohou ztratit shodu; "
            "slovo vzácné v tomto korpusu může přebít název prodejny."
        ),
        "Ověřit český analyzér a oddělené váhy identity prodejny.",
    ),
    "bm25_norm_store": (
        "BM25 · normalizovaný text",
        "Hledá v celém záznamu po sjednocení velikosti písmen, HTML entit a diakritiky.",
        (
            "Odstranění diakritiky není skloňování: brede ≠ breda. V této základní variantě "
            "chybí filtrování gramatických slov i vyšší váha názvu."
        ),
        "Porovnat s diagnostikou v2; novou volbu potvrdit na čerstvých otázkách.",
    ),
    "bm25_norm_fields": (
        "BM25 · části podle polí",
        "Rozdělí prodejnu na kontakty, otevírací dobu a služby; každá část nese identitu.",
        (
            "Rozdělení neřeší české tvary slov. Mění délky dokumentů a počet příležitostí "
            "ke shodě; více částí také znamená více práce při hledání."
        ),
        "Použít při delších zdrojích, pokud měření prokáže přínos konkrétních částí.",
    ),
    "bm25_norm_fixed": (
        "BM25 · pevné úseky",
        "Používá okna 64 slov s překryvem 16 slov uvnitř jedné prodejny.",
        (
            "Pevná hranice může oddělit související údaje. Překryv zvětšuje index a "
            "neodstraňuje slabiny porovnávání slov."
        ),
        "Pro krátké záznamy upřednostnit celý záznam; jiné délky ověřit experimentem.",
    ),
    "e5_store": (
        "E5 · celá prodejna",
        "Multijazyčné embeddingy porovnávají význam dotazu a celého záznamu prodejny.",
        (
            "Vysoká podobnost nepotvrzuje existenci ani správnou identitu prodejny. "
            "I dotaz na neexistující pobočku vrátí sousedy. Načtení modelu a tvorba "
            "embeddingů jsou mimo zobrazenou latenci dotazu."
        ),
        "Rozšířit lidsky ověřené otázky a zvlášť testovat nejistotu a odmítnutí.",
    ),
    "rrf_store": (
        "RRF · BM25 + E5",
        "Spojí pořadí BM25 a E5 pomocí reciprocal-rank fusion se stejnými vahami.",
        (
            "Slabší seznam může zhoršit silnější. Hybridní vyhledávání automaticky "
            "neznamená lepší výsledek; nesčítají se přímo neporovnatelná skóre."
        ),
        "Nejprve zlepšit lexikální větev, pak zkoumat váhy na vývojové sadě.",
    ),
    "bm25_name_only": (
        "BM25 · pouze název",
        "Prohledává jen JSON name, který zde obsahuje i město a adresu.",
        (
            "Je rychlý, ale bez shody v názvu může nevrátit nic. Skloňování zůstává "
            "problém; obsah služeb v popisu se tímto indexem nehledá."
        ),
        "Oddělit vyhledání identity od hledání v obsahu podle typu dotazu.",
    ),
    "bm25_name_boost": (
        "BM25 · vyšší váha názvu",
        "Skóre = 4 × BM25 názvu + BM25 celého záznamu; filtruje gramatická slova.",
        (
            "Vyšší váha nepomůže, když se slova vůbec neshodují. Váha 4 je výchozí "
            "hypotéza, nikoli optimum; součet skóre není nativní BM25F."
        ),
        "Ověřit analyzér, váhy a samostatné pole města na nové sadě.",
    ),
    "bm25_name_boost_fuzzy": (
        "BM25 · název + fuzzy",
        "Přidá k váze názvu omezené rozšíření neznámých slov o varianty vzdálené jednu editaci.",
        (
            "Není to česká lemmatizace. Brněnské → Brněnská a plzeňské → Plzeňská "
            "mohou zaměnit město za ulici v jiném městě. Vylepšení bylo zkoušeno "
            "na již známých otázkách."
        ),
        "Zachovat omezení města a porovnat s českým analyzérem na novém testu.",
    ),
}


def md_text(value: str) -> str:
    """Keep artifact strings as text inside explanatory Markdown."""
    return re.sub(r"([\\`*_\[\]{}()#!|])", r"\\\1", html.escape(str(value))).replace("\n", " ")


def candidates(row: dict) -> list[dict]:
    return row.get("ranking", row.get("candidates_top5", []))


def outcome(row: dict) -> str:
    if row["status"] != "unique":
        return "Nehodnoceno"
    return "Správně" if row["rank"] == 1 else "Chyba v top-1"


def rank_label(row: dict):
    if row["status"] != "unique":
        return "—"
    return row["rank"] if row["rank"] is not None else "Nenalezena"


class BenchmarkResults:
    def __init__(self, reports: dict, snapshot: Snapshot):
        self.reports = reports
        self.names = {
            key: html.unescape(record["name"]) for key, record in snapshot.records.items()
        }

    @classmethod
    def load(cls, snapshot: Snapshot, results_dir: Path = ROOT / "research/results"):
        reports = {}
        if sha256(QUERY_PATH) != QUERY_DIGEST:
            raise ValueError("Frozen query file changed")
        allowed_digests = {QUERY_DIGEST, LEGACY_QUERY_DIGEST}
        for key, (_, filename) in COHORTS.items():
            if filename is None:
                continue
            report = json.loads((results_dir / filename).read_text(encoding="utf-8"))
            source_digest = report.get("source_sha256", report.get("source", {}).get("sha256"))
            if source_digest != snapshot.digest or report["query_sha256"] not in allowed_digests:
                raise ValueError("Benchmark provenance does not match the source/query snapshot")
            # Never combine runs from different fixture versions.
            allowed_digests = {report["query_sha256"]}
            reference = None
            for variant, data in report["variants"].items():
                if variant not in METHODS:
                    raise ValueError(f"Unknown recorded method: {variant}")
                labels = {
                    row["id"]: (row["query"], row["status"], row["expected_store_ids"])
                    for row in data["queries"]
                }
                if len(labels) != len(data["queries"]) or (
                    reference is not None and labels != reference
                ):
                    raise ValueError("Inconsistent query labels across recorded methods")
                reference = labels
            reports[key] = report
        reports["all_seen"] = cls.combine_reports(reports)
        return cls(reports, snapshot)

    @staticmethod
    def combine_reports(reports: dict) -> dict:
        """Derive a comparable view from raw rows, retaining each method's origin."""
        variants = {}
        reference = None
        for cohort in ("v1_dev", "v1_test", "v2_lexical"):
            for method, data in reports[cohort]["variants"].items():
                # The repeated baseline belongs to the original experiment; do not
                # double its denominator or silently substitute the later timings.
                if cohort == "v2_lexical" and method in variants:
                    continue
                entry = variants.setdefault(method, {"queries": [], "artifacts": []})
                entry["queries"].extend(data["queries"])
                entry["artifacts"].append(f"research/results/{COHORTS[cohort][1]}")
        for data in variants.values():
            data["queries"] = sorted(data["queries"], key=lambda row: row["id"])
            labels = {
                row["id"]: (row["query"], row["status"], row["expected_store_ids"], row["category"])
                for row in data["queries"]
            }
            if len(labels) != len(data["queries"]) or (
                reference is not None and labels != reference
            ):
                raise ValueError("Combined comparison requires identical query IDs and labels")
            reference = labels
            data["metrics"] = retrieval_metrics(data["queries"])
        return {
            "status": "derived_comparison_on_seen_queries_not_a_new_experiment",
            "query_sha256": reports["v1_test"]["query_sha256"],
            "source_sha256": reports["v1_test"]["source"]["sha256"],
            "method_artifacts": {key: data["artifacts"] for key, data in variants.items()},
            "timing_note": "Medians pooled from per-query observations in historical runs; "
            "not a simultaneous performance benchmark.",
            "variants": variants,
        }

    def methods(self, cohort: str) -> list[str]:
        variants = self.reports[cohort]["variants"]
        return sorted(
            variants,
            key=lambda key: (
                -variants[key]["metrics"]["top1_accuracy"],
                -variants[key]["metrics"]["mrr"],
                METHODS[key][0],
            ),
        )

    def summary_rows(self, cohort: str) -> list[list]:
        rows = []
        for method in self.methods(cohort):
            data = self.reports[cohort]["variants"][method]
            metrics = data["metrics"]
            rows.append(
                [
                    METHODS[method][0],
                    f"{metrics['top1_correct']}/{metrics['positive_queries']}",
                    f"{metrics['top1_accuracy']:.1%}".replace("%", " %"),
                    f"{metrics['hit_at_3']:.1%}".replace("%", " %"),
                    round(metrics["mrr"], 3),
                    round(metrics["median_query_ms"], 2),
                ]
            )
        return rows

    def intro(self, cohort: str) -> str:
        data = next(iter(self.reports[cohort]["variants"].values()))
        metrics = data["metrics"]
        targets = {i for row in data["queries"] for i in row["expected_store_ids"]}
        caveat = {
            "all_seen": (
                "**Všech 9 metod na stejných otázkách.** Původní vývoj a test jsou zde "
                "spojené s pozdějšími variantami BM25. Jde o známé otázky, nikoli nový "
                "nezávislý test. Časy pocházejí z různých historických běhů; jsou orientační."
            ),
            "v2_lexical": (
                "**Tento experiment porovnává pouze úpravy BM25.** Používá všech 50 "
                "původních otázek. Pro E5 a RRF vyberte „Všechny metody“."
            ),
            "v1_dev": "**Vývojová polovina:** 25 otázek použitých pro původní výběr řešení.",
            "v1_test": (
                "**Původní testovací polovina:** 25 otázek oddělených před prvním měřením. "
                "Dnes už je známe a použili jsme je i při ladění BM25."
            ),
        }[cohort]
        return (
            f"{caveat}\n\n**{metrics['queries']} dotazů · {metrics['positive_queries']} "
            f"jednoznačných · {metrics['nonunique_queries']} mimo přesnost · "
            f"{len(targets)} cílových prodejen z {len(self.names)} v indexu.**\n\n"
            "Otázky a štítky vytvořil asistent ze zdrojových dat; neprošly nezávislou lidskou "
            "kontrolou. Měříme nalezení správné prodejny, nikoli pravdivost odpovědi chatbota."
        )

    def query_rows(self, cohort: str, method: str, filter_key: str = "all") -> list[dict]:
        rows = self.reports[cohort]["variants"][method]["queries"]
        if filter_key not in FILTERS:
            raise ValueError("Unknown query filter")
        return [
            row
            for row in rows
            if (
                filter_key == "all"
                or (filter_key == "failures" and outcome(row) == "Chyba v top-1")
                or (filter_key == "correct" and outcome(row) == "Správně")
                or (filter_key == "unscored" and row["status"] != "unique")
            )
        ]

    def query_table(self, cohort: str, method: str, filter_key: str) -> list[list]:
        return [
            [
                row["id"],
                row["query"],
                ", ".join(row["expected_store_ids"]) or "—",
                candidates(row)[0]["store_id"] if candidates(row) else "Žádný kandidát",
                rank_label(row),
                outcome(row),
                row["category"],
            ]
            for row in self.query_rows(cohort, method, filter_key)
        ]

    def method_notes(self, cohort: str, method: str) -> str:
        name, mechanism, weakness, next_step = METHODS[method]
        failures = self.query_rows(cohort, method, "failures")
        count = self.reports[cohort]["variants"][method]["metrics"]["positive_queries"]
        examples = "; ".join(f"{row['id']}: {md_text(row['query'])}" for row in failures[:3])
        evidence = (
            f"**Pozorované chyby v top-1: {len(failures)}/{count}.** Příklady: {examples}."
            if failures
            else f"**V této sadě 0/{count} chyb v top-1.** Malý vzorek není důkaz bezchybnosti."
        )
        return (
            f"### {name}\n{mechanism}\n\n{evidence}\n\n"
            f"**Slabiny a omezení:** {weakness}\n\n**Co ověřit dál:** {next_step}"
        )

    def detail(self, cohort: str, method: str, query_id: str | None) -> tuple:
        if query_id is None:
            return ("Pro zvolený filtr nejsou žádné dotazy. Změňte filtr nebo metodu.", [], [], {})
        rows = self.query_rows(cohort, method)
        row = next(item for item in rows if item["id"] == query_id)
        expected = "; ".join(f"{i} · {self.names[i]}" for i in row["expected_store_ids"])
        if row["status"] == "ambiguous":
            expected = "Nejednoznačný dotaz: bez jediné správné cílové prodejny."
        elif row["status"] == "absent":
            expected = "Požadovaná prodejna chybí v referenčním snapshotu."
        hits = candidates(row)
        description = (
            f"### {row['id']} · {md_text(row['query'])}\n"
            f"**Očekávání:** {md_text(expected)}\n\n"
            f"**Výsledek:** {outcome(row)} · **Pořadí správné prodejny:** {rank_label(row)} "
            f"· **Čas dotazu:** {row['query_ms']:.2f} ms.\n\n"
        )
        if not hits:
            description += "Metoda nevrátila žádného kandidáta.\n\n"
        if row["status"] != "unique":
            description += (
                "Vrácení kandidáta není potvrzení existence ani správné odmítnutí. "
                "Tento dotaz nevstupuje do top-1, hit@3 ani MRR.\n\n"
            )
        description += (
            "Níže je nejvýše pět uložených kandidátů. Pořadí očekávané prodejny je převzaté "
            "z celého měřeného výsledku, i když je mimo prvních pět. "
            "Skóre nejsou pravděpodobnosti a nelze je porovnávat mezi metodami."
        )
        candidate_table = [
            [
                index,
                hit["store_id"],
                html.unescape(hit["name"]),
                round(hit["score"], 6),
                "Ano"
                if hit["store_id"] in row["expected_store_ids"]
                else ("Ne" if row["status"] == "unique" else "Nehodnoceno"),
            ]
            for index, hit in enumerate(hits[:5], 1)
        ]
        comparison = []
        for other in self.methods(cohort):
            other_row = next(q for q in self.query_rows(cohort, other) if q["id"] == query_id)
            first = candidates(other_row)
            first_name = (
                f"{first[0]['store_id']} · {html.unescape(first[0]['name'])}"
                if first
                else "Žádný kandidát"
            )
            comparison.append(
                [
                    METHODS[other][0],
                    first_name,
                    rank_label(other_row),
                    outcome(other_row),
                ]
            )
        return description, candidate_table, comparison, row

    def provenance(self, cohort: str) -> dict:
        report = self.reports[cohort]
        return {key: value for key, value in report.items() if key != "variants"} | {
            "artifact": f"research/results/{COHORTS[cohort][1]}"
            if COHORTS[cohort][1]
            else "Derived in memory from the method_artifacts listed above"
        }
