"""Experimental name-focused lexical retrieval; preserves full answer evidence."""

from __future__ import annotations

import re
from dataclasses import replace

from haystack import Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from rapidfuzz.distance import DamerauLevenshtein

from o2_rag.data import documents, normalize

LEXICAL_VARIANTS = ("bm25_name_only", "bm25_name_boost", "bm25_name_boost_fuzzy")
# A small grammatical list, deliberately not a collection of per-store aliases.
# Applied to BOTH fields and the query in the boosted variants; digits are preserved.
STOP_WORDS = frozenset(
    [
        "a",
        "i",
        "v",
        "ve",
        "na",
        "do",
        "od",
        "u",
        "z",
        "ze",
        "s",
        "se",
        "k",
        "ke",
        "o",
        "pro",
        "je",
        "jsou",
        "ma",
        "maji",
        "jak",
        "jaky",
        "jaka",
        "jake",
        "jaky",
        "je",
        "kdy",
        "kde",
        "co",
        "mi",
        "prosim",
        "the",
        "a",
        "an",
        "in",
        "at",
        "of",
        "to",
        "for",
        "is",
        "are",
        "what",
        "which",
        "when",
        "where",
        "does",
        "do",
        "me",
        "please",
    ]
)


def tokens(text: str, remove_stop_words: bool) -> list[str]:
    terms = re.findall(r"\w+", normalize(text))
    return [t for t in terms if not remove_stop_words or t not in STOP_WORDS]


def expand_terms(terms: list[str], vocabulary: set[str]) -> dict[str, list[str]]:
    result = {}
    for term in dict.fromkeys(terms):
        if len(term) < 5 or not term.isalpha() or term in vocabulary:
            continue
        matches = sorted(
            word
            for word in vocabulary
            if len(word) >= 4
            and word.isalpha()
            and DamerauLevenshtein.distance(term, word, score_cutoff=1) <= 1
        )
        if matches:
            result[term] = matches
    return result


class NameBM25:
    def __init__(self, snapshot, variant: str):
        if variant not in LEXICAL_VARIANTS:
            raise ValueError(f"Unknown lexical variant: {variant}")
        self.variant = variant
        self.boosted = variant != "bm25_name_only"
        self.originals = {d.meta["store_id"]: d for d in documents(snapshot)}
        self.pipelines = {}
        self.vocabulary: set[str] = set()
        for field in ("name", "body") if self.boosted else ("name",):
            search_docs = []
            for sid, original in self.originals.items():
                text = snapshot.records[sid]["name"] if field == "name" else original.content
                terms = tokens(text, self.boosted)
                if field == "name":
                    self.vocabulary.update(terms)
                search_docs.append(replace(original, content=" ".join(terms)))
            store = InMemoryDocumentStore(bm25_algorithm="BM25L", shared=False)
            store.write_documents(search_docs)
            pipeline = Pipeline()
            pipeline.add_component(
                "retrieve", InMemoryBM25Retriever(store, top_k=len(search_docs), scale_score=False)
            )
            self.pipelines[field] = pipeline

    def search(self, query: str):
        from o2_rag.retrieval import Hit

        terms = tokens(query, self.boosted)
        expansion = expand_terms(terms, self.vocabulary) if self.variant.endswith("_fuzzy") else {}
        expanded_terms = list(
            dict.fromkeys([*terms, *(t for values in expansion.values() for t in values)])
        )
        query_text = " ".join(expanded_terms)
        scores = {}
        for field, pipeline in self.pipelines.items():
            docs = pipeline.run({"retrieve": {"query": query_text}})["retrieve"]["documents"]
            scores[field] = {d.meta["store_id"]: float(d.score or 0) for d in docs}
        results = []
        for sid, original in self.originals.items():
            name_score = scores["name"].get(sid, 0)
            body_score = scores.get("body", {}).get(sid, 0)
            weight = 4 if self.boosted else 1
            score = weight * name_score + body_score
            if score <= 0:
                continue
            detail = {
                "query_terms": terms,
                "expansions": expansion,
                "searched_terms": expanded_terms,
                "name_score": name_score,
                "name_weight": weight,
                "body_score": body_score,
                "formula": "4 * name_score + body_score" if self.boosted else "name_score",
            }
            doc = replace(original, meta={**original.meta, "lexical_analysis": detail})
            results.append(Hit(sid, score, doc))
        return sorted(results, key=lambda h: (-h.score, h.store_id))
