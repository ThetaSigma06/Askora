from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.documents import Document

RetrievalMode = Literal["vector", "hybrid"]

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")


@dataclass(frozen=True)
class RetrievalConfig:
    mode: RetrievalMode = "hybrid"
    top_k: int = 5
    candidate_pool_size: int = 15
    rrf_k: int = 60
    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    min_relevance_score: float = 0.25

    def __post_init__(self) -> None:
        if self.mode not in {"vector", "hybrid"}:
            raise ValueError(f"Unsupported retrieval mode: {self.mode}")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.candidate_pool_size < self.top_k:
            object.__setattr__(self, "candidate_pool_size", self.top_k)
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document: Document
    score: float
    method: str
    vector_score: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while keeping hyphenated policy IDs searchable (e.g. HR-204)."""
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.findall(text.lower()):
        tokens.append(match)
        if "-" in match:
            tokens.extend(part for part in match.split("-") if part)
    return tokens


def chunk_key(document: Document, fallback_index: int = 0) -> str:
    """Stable identifier for fusing chunks returned from different retrievers."""
    doc_id = document.metadata.get("document_id")
    chunk_num = document.metadata.get("chunk")
    if doc_id and chunk_num is not None:
        return f"{doc_id}::chunk:{chunk_num}"
    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page", "")
    prefix = " ".join(document.page_content.split())[:80]
    return f"{source}::{page}::{chunk_num}::{prefix}::{fallback_index}"


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    *,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Combine vector and BM25 ranked lists using Reciprocal Rank Fusion (RRF).

    score(d) = sum_r( weight_r / (rrf_k + rank_r(d)) )
    """
    fused_scores: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        key = item.chunk_id
        fused_scores[key] = fused_scores.get(key, 0.0) + (vector_weight / (rrf_k + rank))
        entry = records.setdefault(
            key,
            {
                "document": item.document,
                "vector_score": None,
                "bm25_score": None,
                "vector_rank": None,
                "bm25_rank": None,
            },
        )
        entry["vector_score"] = item.vector_score if item.vector_score is not None else item.score
        entry["vector_rank"] = rank

    for rank, item in enumerate(bm25_results, start=1):
        key = item.chunk_id
        fused_scores[key] = fused_scores.get(key, 0.0) + (bm25_weight / (rrf_k + rank))
        entry = records.setdefault(
            key,
            {
                "document": item.document,
                "vector_score": None,
                "bm25_score": None,
                "vector_rank": None,
                "bm25_rank": None,
            },
        )
        entry["bm25_score"] = item.bm25_score if item.bm25_score is not None else item.score
        entry["bm25_rank"] = rank

    # Normalize RRF scores onto [0, 1] relative to theoretical maximum (rank 1 in both lists)
    max_possible = (vector_weight + bm25_weight) / (rrf_k + 1)
    sorted_keys = sorted(
        fused_scores.keys(),
        key=lambda key: (
            -fused_scores[key],
            records[key]["vector_rank"] if records[key]["vector_rank"] is not None else 10**6,
            records[key]["bm25_rank"] if records[key]["bm25_rank"] is not None else 10**6,
            key,
        ),
    )

    output: list[RetrievedChunk] = []
    for key in sorted_keys[:top_k]:
        entry = records[key]
        raw_rrf = fused_scores[key]
        normalized = (raw_rrf / max_possible) if max_possible > 0 else 0.0
        output.append(
            RetrievedChunk(
                chunk_id=key,
                document=entry["document"],
                score=max(0.0, min(1.0, normalized)),
                method="hybrid",
                vector_score=entry["vector_score"],
                bm25_score=entry["bm25_score"],
                vector_rank=entry["vector_rank"],
                bm25_rank=entry["bm25_rank"],
            )
        )
    return output


class BM25Index:
    """In-memory BM25 keyword index synchronized with the active Chroma collection."""

    def __init__(self, chunk_ids: list[str], documents: list[Document]) -> None:
        self._chunk_ids = chunk_ids
        self._documents = documents
        self._tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in documents]
        self._token_sets = [set(tokens) for tokens in self._tokenized_corpus]
        self._bm25 = None

        if self._tokenized_corpus and any(self._tokenized_corpus):
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self._tokenized_corpus)
            # Prevent Okapi IDF from collapsing to <= 0 on tiny corpora (e.g., 1-2 chunks).
            for term, idf_val in list(self._bm25.idf.items()):
                if idf_val <= 0:
                    self._bm25.idf[term] = 0.01

    def __len__(self) -> int:
        return len(self._documents)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not self._bm25 or not query.strip():
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            (
                (idx, float(score))
                for idx, score in enumerate(scores)
                if float(score) > 0.0 and (query_token_set & self._token_sets[idx])
            ),
            key=lambda pair: (-pair[1], pair[0]),
        )
        if not ranked:
            return []

        max_score = ranked[0][1]
        results: list[RetrievedChunk] = []
        for rank, (idx, raw_score) in enumerate(ranked[:top_k], start=1):
            normalized = (raw_score / max_score) if max_score > 0 else 0.0
            results.append(
                RetrievedChunk(
                    chunk_id=self._chunk_ids[idx],
                    document=self._documents[idx],
                    score=max(0.0, min(1.0, normalized)),
                    method="bm25",
                    bm25_score=raw_score,
                    bm25_rank=rank,
                )
            )
        return results
