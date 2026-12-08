"""SQLite-backed LangChain BaseStore for persistent Parent Document storage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterator, Sequence

from langchain_core.documents import Document
from langchain_core.stores import BaseStore


class SQLiteDocstore(BaseStore[str, Document]):
    """Persistent key-value store for Parent Documents implementing LangChain BaseStore."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_documents (
                    doc_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def mget(self, keys: Sequence[str]) -> list[Document | None]:
        if not keys:
            return []
        placeholders = ",".join("?" for _ in keys)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT doc_id, payload_json FROM parent_documents WHERE doc_id IN ({placeholders})",
                list(keys),
            ).fetchall()
        row_map = {doc_id: json.loads(payload) for doc_id, payload in rows}
        results: list[Document | None] = []
        for k in keys:
            item = row_map.get(k)
            if item is None:
                results.append(None)
            else:
                results.append(Document(page_content=item["page_content"], metadata=item["metadata"]))
        return results

    def mset(self, key_value_pairs: Sequence[tuple[str, Document]]) -> None:
        if not key_value_pairs:
            return
        rows = [
            (
                k,
                json.dumps(
                    {"page_content": doc.page_content, "metadata": doc.metadata},
                    ensure_ascii=False,
                ),
            )
            for k, doc in key_value_pairs
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO parent_documents (doc_id, payload_json)
                VALUES (?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                rows,
            )
            conn.commit()

    def mdelete(self, keys: Sequence[str]) -> None:
        if not keys:
            return
        placeholders = ",".join("?" for _ in keys)
        with self._connect() as conn:
            conn.execute(f"DELETE FROM parent_documents WHERE doc_id IN ({placeholders})", list(keys))
            conn.commit()

    def clear(self) -> None:
        """Delete all stored Parent Documents prior to clean rebuild."""
        with self._connect() as conn:
            conn.execute("DELETE FROM parent_documents")
            conn.commit()

    def yield_keys(self, *, prefix: str | None = None) -> Iterator[str]:
        with self._connect() as conn:
            if prefix:
                rows = conn.execute(
                    "SELECT doc_id FROM parent_documents WHERE doc_id LIKE ? ORDER BY doc_id",
                    (f"{prefix}%",),
                ).fetchall()
            else:
                rows = conn.execute("SELECT doc_id FROM parent_documents ORDER BY doc_id").fetchall()
        for (doc_id,) in rows:
            yield doc_id

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM parent_documents").fetchone()
        return int(row[0]) if row else 0
