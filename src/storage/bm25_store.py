"""Persistent BM25Okapi sparse index synchronized with Child Chunks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.retrieval.arabic_normalizer import tokenize_for_bm25


class BM25ChildStore:
    """Persists normalized Child token lists to JSON and builds BM25Okapi on load."""

    def __init__(self, index_path: Path, k1: float = 1.5, b: float = 0.75) -> None:
        self.index_path = Path(index_path)
        self.k1 = k1
        self.b = b
        self.records: list[dict[str, Any]] = []
        self.documents: list[Document] = []
        self.bm25: BM25Okapi | None = None

    def build_and_save(self, children: list[Document]) -> int:
        """Tokenize Child Chunks, serialize to JSON, and initialize BM25Okapi."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.records = []
        tokenized_corpus: list[list[str]] = []
        self.documents = list(children)

        for doc in children:
            tokens = tokenize_for_bm25(doc.page_content)
            tokenized_corpus.append(tokens)
            self.records.append({
                "child_id": doc.metadata["child_id"],
                "page_content": doc.page_content,
                "metadata": doc.metadata,
                "tokens": tokens,
            })

        payload = {
            "k1": self.k1,
            "b": self.b,
            "count": len(self.records),
            "records": self.records,
        }
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        return len(self.records)

    def load(self) -> int:
        """Load persisted BM25 corpus from disk and instantiate BM25Okapi."""
        if not self.index_path.exists():
            raise FileNotFoundError(f"BM25 index file not found: {self.index_path}")
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.k1 = float(payload.get("k1", self.k1))
        self.b = float(payload.get("b", self.b))
        self.records = payload["records"]
        self.documents = [
            Document(page_content=r["page_content"], metadata=r["metadata"])
            for r in self.records
        ]
        tokenized_corpus = [r["tokens"] for r in self.records]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        return len(self.records)

    def search(self, query: str, k: int = 15) -> list[tuple[Document, float]]:
        """Score normalized query tokens against BM25Okapi and return top-k hits."""
        if self.bm25 is None:
            self.load()
        assert self.bm25 is not None
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )[:k]
        return [
            (self.documents[idx], float(scores[idx]))
            for idx in ranked_indices
            if float(scores[idx]) > 0.0
        ]
