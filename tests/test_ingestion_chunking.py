"""Unit tests for Phase 2 book ingestion, chunking, normalizer, and Docstore."""

from __future__ import annotations

from pathlib import Path

from src.config.settings import get_settings
from src.ingestion.book_loader import load_parent_documents
from src.ingestion.chunker import ChildChunker
from src.retrieval.arabic_normalizer import normalize_for_bm25, tokenize_for_bm25
from src.storage.docstore import SQLiteDocstore


def test_arabic_bm25_normalizer_preserves_negation_particles() -> None:
    tokens = tokenize_for_bm25("ما معنى لا إله إلا الله؟ النفي والإثبات")
    assert "لا" in tokens
    assert "اله" in tokens
    assert "الا" in tokens
    assert "الله" in tokens
    assert normalize_for_bm25("الشَّرْطُ ٤") == "الشرط 4"


def test_load_47_parents_without_front_matter_or_ornaments() -> None:
    settings = get_settings()
    parents = load_parent_documents(settings.resolve_path(settings.book_json_path))
    assert len(parents) == 47

    all_block_ids = [bid for p in parents for bid in p.metadata["block_ids"]]
    # 138 total blocks - 9 front_matter - 1 SEC_05_BLOCK_012 ornament = 128 blocks
    assert len(all_block_ids) == 128
    assert "SEC_05_BLOCK_012" not in all_block_ids
    assert all(not bid.startswith("BOOK_TAWHID_BLOCK") for bid in all_block_ids)

    # All 37 global references must appear across the loaded Parents
    all_ref_ids = {rid for p in parents for rid in p.metadata["reference_ids"]}
    assert len(all_ref_ids) == 37

    # SEC_04 coalesced into 4 Parents and verses are not broken mid-ayah
    sec4_parents = [p for p in parents if p.metadata["section_id"] == "SEC_04"]
    assert len(sec4_parents) == 4
    grp3 = next(p for p in sec4_parents if p.metadata["parent_id"] == "PARENT_SEC_04_GRP_03")
    assert "SEC_04_BLOCK_004" in grp3.metadata["block_ids"]
    assert "SEC_04_BLOCK_017" in grp3.metadata["block_ids"]


def test_child_chunker_token_bounds_and_sqlite_docstore(tmp_path: Path) -> None:
    settings = get_settings()
    parents = load_parent_documents(settings.resolve_path(settings.book_json_path))
    chunker = ChildChunker(
        tokenizer_path=settings.resolve_path(settings.embedding_model_path),
        intact_max_tokens=settings.child_intact_max_tokens,
        target_tokens=settings.child_target_tokens,
        overlap_tokens=settings.child_overlap_tokens,
    )
    children = chunker.chunk_parents(parents)
    assert 55 <= len(children) <= 95

    child_ids = [c.metadata["child_id"] for c in children]
    assert len(child_ids) == len(set(child_ids))

    # Every parent_id referenced by a child exists in SQLiteDocstore
    db_path = tmp_path / "docstore.sqlite"
    store = SQLiteDocstore(db_path)
    store.mset([(p.metadata["parent_id"], p) for p in parents])
    assert store.count() == 47
    fetched = store.mget(["PARENT_SEC_03_TOPIC_01", "PARENT_SEC_05_TOPIC_07"])
    assert fetched[0] is not None and "العلم" in fetched[0].metadata["retrieval_title"]
    assert fetched[1] is not None and "السحر" in fetched[1].metadata["retrieval_title"]
