"""Local BAAI/bge-reranker-v2-m3 Cross-Encoder reranking."""

from __future__ import annotations

import math
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.retrieval.hybrid_retriever import FusedChildCandidate
from src.storage.chroma_store import resolve_device_and_dtype


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class LocalBGEReranker:
    """Multilingual Cross-Encoder reranker loaded strictly from local directory."""

    def __init__(
        self,
        model_path: Path,
        max_length: int = 1024,
        device_cfg: str = "auto",
        dtype_cfg: str = "float16",
    ) -> None:
        device, torch_dtype = resolve_device_and_dtype(device_cfg, dtype_cfg)
        self.device = device
        self.model = CrossEncoder(
            str(model_path),
            max_length=max_length,
            device=device,
            local_files_only=True,
            model_kwargs={"torch_dtype": torch_dtype},
        )

    def rerank(
        self,
        query: str,
        candidates: list[FusedChildCandidate],
        top_k: int = 8,
    ) -> list[FusedChildCandidate]:
        """Score (query, child_text) pairs in one batch and return top-k descending."""
        if not candidates:
            return []

        pairs = [(query, cand.document.page_content) for cand in candidates]
        raw_logits = self.model.predict(pairs, batch_size=len(pairs), show_progress_bar=False)

        for cand, logit in zip(candidates, raw_logits):
            val = float(logit)
            cand.rerank_logit = val
            cand.rerank_score = _sigmoid(val)

        ranked = sorted(
            candidates,
            key=lambda c: (c.rerank_score or 0.0, c.rrf_score),
            reverse=True,
        )
        return ranked[:top_k]
