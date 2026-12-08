"""Integration tests for Hybrid RRF retrieval, local BGE-Reranker-v2-M3, and Parent hydration."""

from __future__ import annotations

import pytest

from src.config.settings import get_settings
from src.ingestion.chunker import ChildChunker
from src.retrieval.hybrid_retriever import HybridRRFRetriever
from src.retrieval.hydrator import ParentHydrator
from src.retrieval.reranker import LocalBGEReranker
from src.storage.bm25_store import BM25ChildStore
from src.storage.chroma_store import ChromaChildStore, build_local_bge_m3_embeddings
from src.storage.docstore import SQLiteDocstore


@pytest.fixture(scope="module")
def retrieval_stack():
    settings = get_settings()
    chroma_dir = settings.resolve_path(settings.chroma_persist_dir)
    docstore_path = settings.resolve_path(settings.parent_docstore_path)
    bm25_path = settings.resolve_path(settings.bm25_index_path)

    if not chroma_dir.exists() or not docstore_path.exists() or not bm25_path.exists():
        pytest.skip("Persistent indexes not built yet; run scripts/build_index.py first.")

    emb_path = settings.resolve_path(settings.embedding_model_path)
    embeddings = build_local_bge_m3_embeddings(
        model_path=emb_path,
        device_cfg=settings.model_device,
        dtype_cfg=settings.model_dtype,
    )
    chroma_store = ChromaChildStore(
        persist_dir=chroma_dir,
        collection_name=settings.chroma_collection_name,
        embeddings=embeddings,
    )
    bm25_store = BM25ChildStore(bm25_path)
    bm25_store.load()
    docstore = SQLiteDocstore(docstore_path)
    chunker = ChildChunker(tokenizer_path=emb_path)
    hybrid = HybridRRFRetriever(
        chroma_store=chroma_store,
        bm25_store=bm25_store,
        dense_top_k=settings.dense_top_k,
        bm25_top_k=settings.bm25_top_k,
        rrf_k=settings.rrf_k,
    )
    reranker = LocalBGEReranker(
        model_path=settings.resolve_path(settings.reranker_model_path),
        max_length=settings.rerank_max_length,
        device_cfg=settings.model_device,
        dtype_cfg=settings.model_dtype,
    )
    hydrator = ParentHydrator(
        docstore=docstore,
        token_counter=chunker.count_tokens,
        max_parents_default=settings.max_parents_default,
        max_parents_expanded=settings.max_parents_expanded,
        context_token_budget=settings.context_token_budget,
    )
    return chroma_store, hybrid, reranker, hydrator


def test_chroma_collection_uses_cosine(retrieval_stack) -> None:
    chroma_store, _, _, _ = retrieval_stack
    coll = chroma_store.client.get_collection(chroma_store.collection_name)
    assert chroma_store.assert_cosine_metric(coll) == "cosine"
    assert chroma_store.count() >= 50


@pytest.mark.parametrize(
    "query,expected_section",
    [
        ("ما معنى لا إله إلا الله؟", "SEC_04"),
        ("ما هي شروط لا إله إلا الله السبعة؟", "SEC_03"),
        ("ما حكم السحر في نواقض الإسلام؟", "SEC_05"),
        ("اذكر فضائل لا إله إلا الله في القرآن الكريم", "SEC_02"),
    ],
)
def test_hybrid_rerank_hydrate_sections(retrieval_stack, query: str, expected_section: str) -> None:
    _, hybrid, reranker, hydrator = retrieval_stack
    fused = hybrid.retrieve(query, top_n=20)
    assert len(fused) > 0
    reranked = reranker.rerank(query, fused, top_k=8)
    bundle = hydrator.hydrate(reranked)
    assert len(bundle.parents) >= 1
    parent_ids = [p.parent_id for p in bundle.parents]
    assert len(parent_ids) == len(set(parent_ids))
    assert any(p.document.metadata["section_id"] == expected_section for p in bundle.parents[:3])
