"""Offline ingestion CLI script to build Parent Docstore, ChromaDB, and BM25 stores."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import get_settings
from src.ingestion.book_loader import load_parent_documents
from src.ingestion.chunker import ChildChunker
from src.storage.bm25_store import BM25ChildStore
from src.storage.chroma_store import ChromaChildStore, build_local_bge_m3_embeddings
from src.storage.docstore import SQLiteDocstore


def main() -> None:
    settings = get_settings()
    book_path = settings.resolve_path(settings.book_json_path)
    emb_path = settings.resolve_path(settings.embedding_model_path)
    chroma_dir = settings.resolve_path(settings.chroma_persist_dir)
    docstore_path = settings.resolve_path(settings.parent_docstore_path)
    bm25_path = settings.resolve_path(settings.bm25_index_path)

    print(f"Loading book from: {book_path}")
    parents = load_parent_documents(book_path)
    print(f"Constructed {len(parents)} Parent Documents.")

    chunker = ChildChunker(
        tokenizer_path=emb_path,
        intact_max_tokens=settings.child_intact_max_tokens,
        target_tokens=settings.child_target_tokens,
        overlap_tokens=settings.child_overlap_tokens,
    )
    children = chunker.chunk_parents(parents)
    print(f"Generated {len(children)} Child Chunks.")

    docstore = SQLiteDocstore(docstore_path)
    docstore.clear()
    docstore.mset([(p.metadata["parent_id"], p) for p in parents])
    print(f"Stored {docstore.count()} Parents in SQLite Docstore: {docstore_path}")

    bm25_store = BM25ChildStore(bm25_path)
    bm25_count = bm25_store.build_and_save(children)
    print(f"Saved {bm25_count} Children in BM25 index: {bm25_path}")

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
    chroma_count = chroma_store.rebuild(children)
    space = chroma_store.assert_cosine_metric(
        chroma_store.client.get_collection(settings.chroma_collection_name)
    )
    print(f"Indexed {chroma_count} Children in ChromaDB ({chroma_dir}) with HNSW space='{space}'.")


if __name__ == "__main__":
    main()
