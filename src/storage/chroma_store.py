"""Local BGE-M3 embedding loader and ChromaDB PersistentClient (HNSW Cosine) store."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import torch
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def resolve_device_and_dtype(device_cfg: str, dtype_cfg: str) -> tuple[str, torch.dtype]:
    """Resolve effective compute device and torch dtype without downloading anything."""
    if device_cfg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_cfg

    if device == "cpu":
        return "cpu", torch.float32
    if dtype_cfg == "float32":
        return device, torch.float32
    return device, torch.float16


def build_local_bge_m3_embeddings(
    model_path: Path,
    device_cfg: str = "auto",
    dtype_cfg: str = "float16",
) -> HuggingFaceEmbeddings:
    """Instantiate local BAAI/bge-m3 HuggingFaceEmbeddings strictly offline."""
    device, torch_dtype = resolve_device_and_dtype(device_cfg, dtype_cfg)
    return HuggingFaceEmbeddings(
        model_name=str(model_path),
        model_kwargs={
            "device": device,
            "local_files_only": True,
            "model_kwargs": {"torch_dtype": torch_dtype},
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 16,
        },
    )


class ChromaChildStore:
    """Persistent ChromaDB HNSW Cosine vector store for Child Chunks."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str,
        embeddings: HuggingFaceEmbeddings,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.vectorstore = self._init_vectorstore()

    def _create_or_get_collection(self) -> chromadb.Collection:
        """Create or retrieve collection with explicit HNSW Cosine configuration."""
        try:
            collection = self.client.get_or_create_collection(
                name=self.collection_name,
                configuration={
                    "hnsw": {
                        "space": "cosine",
                        "ef_construction": 200,
                        "ef_search": 100,
                        "max_neighbors": 16,
                    }
                },
            )
        except TypeError:
            # Compatibility fallback for older ChromaDB versions
            collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "hnsw:construction_ef": 200,
                    "hnsw:search_ef": 100,
                    "hnsw:M": 16,
                },
            )
        self.assert_cosine_metric(collection)
        return collection

    @staticmethod
    def assert_cosine_metric(collection: chromadb.Collection) -> str:
        """Verify that the active ChromaDB HNSW collection explicitly uses cosine distance."""
        cfg = getattr(collection, "configuration_json", None) or {}
        hnsw_cfg = cfg.get("hnsw") if isinstance(cfg, dict) else None
        if isinstance(hnsw_cfg, dict) and hnsw_cfg.get("space"):
            space = str(hnsw_cfg["space"]).lower()
        else:
            meta = collection.metadata or {}
            space = str(meta.get("hnsw:space", "")).lower()

        if space != "cosine":
            raise RuntimeError(
                f"ChromaDB collection '{collection.name}' HNSW space is '{space or 'default/l2'}', expected 'cosine'."
            )
        return space

    def _init_vectorstore(self) -> Chroma:
        self._create_or_get_collection()
        return Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
        )

    def rebuild(self, children: list[Document]) -> int:
        """Drop and cleanly rebuild the collection with deterministic child IDs."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.vectorstore = self._init_vectorstore()
        ids = [c.metadata["child_id"] for c in children]
        self.vectorstore.add_documents(documents=children, ids=ids)
        return self.count()

    def count(self) -> int:
        return self.client.get_collection(self.collection_name).count()

    def similarity_search_with_scores(self, query: str, k: int = 15) -> list[tuple[Document, float]]:
        """Return top-k Child Documents with similarity/distance score from ChromaDB."""
        return self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
