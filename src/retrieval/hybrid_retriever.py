"""Hybrid Dense + BM25 Child Retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from src.storage.bm25_store import BM25ChildStore
from src.storage.chroma_store import ChromaChildStore


@dataclass
class FusedChildCandidate:
    """Child Chunk candidate carrying Dense, BM25, and RRF rank diagnostics."""

    document: Document
    child_id: str
    parent_id: str
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rerank_logit: float | None = None
    rerank_score: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class HybridRRFRetriever:
    """Fuses BGE-M3 Dense retrieval and BM25Okapi sparse retrieval via RRF."""

    def __init__(
        self,
        chroma_store: ChromaChildStore,
        bm25_store: BM25ChildStore,
        dense_top_k: int = 15,
        bm25_top_k: int = 15,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.chroma_store = chroma_store
        self.bm25_store = bm25_store
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def retrieve_dense(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        return self.chroma_store.similarity_search_with_scores(query, k=k or self.dense_top_k)

    def retrieve_bm25(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        return self.bm25_store.search(query, k=k or self.bm25_top_k)

    def fuse_rrf(
        self,
        dense_hits: list[tuple[Document, float]],
        bm25_hits: list[tuple[Document, float]],
        top_n: int = 20,
    ) -> list[FusedChildCandidate]:
        """Combine ranked Dense and BM25 Child lists using Reciprocal Rank Fusion."""
        fused_map: dict[str, FusedChildCandidate] = {}

        for rank, (doc, score) in enumerate(dense_hits, start=1):
            cid = doc.metadata["child_id"]
            pid = doc.metadata["parent_id"]
            contrib = self.dense_weight / (self.rrf_k + rank)
            if cid not in fused_map:
                fused_map[cid] = FusedChildCandidate(
                    document=doc,
                    child_id=cid,
                    parent_id=pid,
                    rrf_score=contrib,
                    dense_rank=rank,
                    dense_score=float(score),
                )
            else:
                fused_map[cid].rrf_score += contrib
                fused_map[cid].dense_rank = rank
                fused_map[cid].dense_score = float(score)

        for rank, (doc, score) in enumerate(bm25_hits, start=1):
            cid = doc.metadata["child_id"]
            pid = doc.metadata["parent_id"]
            contrib = self.bm25_weight / (self.rrf_k + rank)
            if cid not in fused_map:
                fused_map[cid] = FusedChildCandidate(
                    document=doc,
                    child_id=cid,
                    parent_id=pid,
                    rrf_score=contrib,
                    bm25_rank=rank,
                    bm25_score=float(score),
                )
            else:
                fused_map[cid].rrf_score += contrib
                fused_map[cid].bm25_rank = rank
                fused_map[cid].bm25_score = float(score)

        sorted_candidates = sorted(
            fused_map.values(),
            key=lambda c: c.rrf_score,
            reverse=True,
        )
        return sorted_candidates[:top_n]

    def retrieve(self, query: str, top_n: int = 20) -> list[FusedChildCandidate]:
        """Run Dense + BM25 and return deduplicated RRF-fused Child candidates."""
        dense_hits = self.retrieve_dense(query)
        bm25_hits = self.retrieve_bm25(query)
        return self.fuse_rrf(dense_hits, bm25_hits, top_n=top_n)
