"""Haystack retrieval components with an explicit store-level ranking contract."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

from haystack import Document, Pipeline
from haystack.components.retrievers.in_memory import (
    InMemoryBM25Retriever,
    InMemoryEmbeddingRetriever,
)
from haystack.document_stores.in_memory import InMemoryDocumentStore

from o2_rag.data import Snapshot, documents, normalize

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
VARIANTS = (
    "bm25_raw_store",
    "bm25_norm_store",
    "bm25_norm_fields",
    "bm25_norm_fixed",
    "e5_store",
    "rrf_store",
)
# Keep VARIANTS frozen for reproduction of the original v1 experiment/report.
AVAILABLE_VARIANTS = VARIANTS + ("bm25_name_only", "bm25_name_boost", "bm25_name_boost_fuzzy")


@dataclass
class Hit:
    store_id: str
    score: float
    document: Document

    def summary(self) -> dict:
        result = {
            "store_id": self.store_id,
            "score": self.score,
            "chunk_id": self.document.id,
            "name": self.document.meta["name"],
            "source_url": self.document.meta["source_url"],
        }
        if "lexical_analysis" in self.document.meta:
            result["lexical_analysis"] = self.document.meta["lexical_analysis"]
        return result


def store_hits(docs: list[Document]) -> list[Hit]:
    seen = set()
    result = []
    for doc in sorted(docs, key=lambda x: (-float(x.score or 0), x.id)):
        store_id = doc.meta["store_id"]
        if store_id not in seen:
            result.append(Hit(store_id, float(doc.score or 0), doc))
            seen.add(store_id)
    return result


def reciprocal_rank_fusion(rankings: list[list[Hit]], constant: int = 60) -> list[Hit]:
    scores: dict[str, float] = {}
    examples: dict[str, Document] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.store_id] = scores.get(hit.store_id, 0) + 1 / (constant + rank)
            examples.setdefault(hit.store_id, hit.document)
    return [
        Hit(key, value, examples[key])
        for key, value in sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    ]


class BM25:
    def __init__(self, snapshot: Snapshot, layout: str = "store", normalized: bool = True):
        self.normalized = normalized
        docs = documents(snapshot, layout, normalized)
        self.document_count = len(docs)
        self.store = InMemoryDocumentStore(bm25_algorithm="BM25L")
        self.store.write_documents(docs)
        self.pipeline = Pipeline()
        self.pipeline.add_component(
            "retrieve",
            InMemoryBM25Retriever(
                document_store=self.store,
                top_k=len(docs),
                scale_score=False,
            ),
        )

    def search(self, query: str) -> list[Hit]:
        query = normalize(query) if self.normalized else query
        return store_hits(
            self.pipeline.run({"retrieve": {"query": query}})["retrieve"]["documents"]
        )


class Dense:
    def __init__(self, snapshot: Snapshot):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(4)
        started = time.perf_counter()
        self.model = SentenceTransformer(
            MODEL, revision=REVISION, device="cpu", local_files_only=True, trust_remote_code=False
        )
        self.model.max_seq_length = 512
        self.model.encode(["query: warmup"], normalize_embeddings=True, show_progress_bar=False)
        self.startup_seconds = time.perf_counter() - started
        docs = documents(snapshot)
        texts = [f"passage: {d.content}" for d in docs]
        lengths = [len(self.model.tokenizer(t, truncation=False)["input_ids"]) for t in texts]
        self.token_stats = {
            "maximum": max(lengths),
            "truncated_documents": sum(n > 512 for n in lengths),
        }
        started = time.perf_counter()
        vectors = self.model.encode(
            texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
        )
        self.index_seconds = time.perf_counter() - started
        docs = [
            replace(doc, embedding=vector.tolist())
            for doc, vector in zip(docs, vectors, strict=True)
        ]
        self.store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        self.store.write_documents(docs)
        self.pipeline = Pipeline()
        self.pipeline.add_component(
            "retrieve",
            InMemoryEmbeddingRetriever(
                document_store=self.store,
                top_k=len(docs),
                return_embedding=False,
            ),
        )

    def search(self, query: str) -> list[Hit]:
        vector = self.model.encode(
            f"query: {query}", normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        docs = self.pipeline.run({"retrieve": {"query_embedding": vector}})["retrieve"]["documents"]
        return store_hits(docs)


class RetrievalLab:
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.engines = {}
        self.setup_seconds = {}

    def prepare(self, variant: str) -> None:
        if variant not in AVAILABLE_VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        if variant in self.engines:
            return
        started = time.perf_counter()
        if variant.startswith("bm25_name_"):
            from o2_rag.lexical import NameBM25

            self.engines[variant] = NameBM25(self.snapshot, variant)
        elif variant.startswith("bm25_"):
            _, normalization, layout = variant.split("_")
            self.engines[variant] = BM25(self.snapshot, layout, normalization == "norm")
        elif variant == "e5_store":
            self.engines[variant] = Dense(self.snapshot)
        else:
            self.prepare("bm25_norm_store")
            self.prepare("e5_store")
            self.engines[variant] = True
        self.setup_seconds[variant] = time.perf_counter() - started

    def search(self, query: str, variant: str = "bm25_norm_store") -> list[Hit]:
        self.prepare(variant)
        if variant == "rrf_store":
            return reciprocal_rank_fusion(
                [
                    self.search(query, "bm25_norm_store"),
                    self.search(query, "e5_store"),
                ]
            )
        return self.engines[variant].search(query)
