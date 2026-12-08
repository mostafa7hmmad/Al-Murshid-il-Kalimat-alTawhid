"""Persistent SQLite storage for per-user sessions and Gemini-style chat history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.schemas.models import RecommendedVideo
from src.schemas.state import ConversationState, ConversationTurn


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate_title(text: str, max_len: int = 44) -> str:
    clean = " ".join((text or "").split())
    if not clean:
        return "محادثة جديدة"
    return clean if len(clean) <= max_len else clean[: max_len - 1].rstrip() + "…"


class ChatHistoryStore:
    """Thread-safe SQLite store persisting users, chat sessions, and full turn histories."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    persona_introduced INTEGER NOT NULL DEFAULT 0,
                    shown_identity_kinds TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT,
                    response_language TEXT NOT NULL DEFAULT 'ar',
                    recommended_resources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_user_updated
                    ON sessions(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                    ON messages(session_id, id ASC);
                """
            )

    def ensure_user(self, user_id: str) -> None:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO users(user_id, created_at) VALUES (?, ?)",
                (user_id, now),
            )

    def create_session(
        self,
        user_id: str,
        session_id: str,
        title: str = "محادثة جديدة",
    ) -> str:
        self.ensure_user(user_id)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions(
                    session_id, user_id, title, persona_introduced, shown_identity_kinds, created_at, updated_at
                ) VALUES (?, ?, ?, 0, '[]', ?, ?)
                """,
                (session_id, user_id, title, now, now),
            )
        return session_id

    def list_sessions(self, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent non-empty sessions (plus active/empty newest) for a user."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.session_id
                WHERE s.user_id = ?
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def load_session_state(self, session_id: str, user_id: str | None = None) -> ConversationState | None:
        """Reconstruct ConversationState (turns, persona flags, video history) from SQLite."""
        with self._connect() as conn:
            if user_id is not None:
                sess = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
                    (session_id, user_id),
                ).fetchone()
            else:
                sess = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            if sess is None:
                return None

            msg_rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        turns: list[ConversationTurn] = []
        shown_video_ids: list[str] = []
        for row in msg_rows:
            rec_raw = json.loads(row["recommended_resources_json"] or "[]")
            videos = [RecommendedVideo.model_validate(item) for item in rec_raw]
            for v in videos:
                if v.video_id not in shown_video_ids:
                    shown_video_ids.append(v.video_id)
            turns.append(
                ConversationTurn(
                    role=row["role"],
                    content_ar=row["content"],
                    status=row["status"],
                    recommended_resources=videos,
                    timestamp=row["created_at"],
                )
            )

        state = ConversationState(
            session_id=session_id,
            turns=turns,
            persona_introduced=bool(sess["persona_introduced"]),
            shown_identity_kinds=list(json.loads(sess["shown_identity_kinds"] or "[]")),
        )
        state.video_state.shown_video_ids = shown_video_ids
        return state

    def load_ui_messages(self, session_id: str, user_id: str) -> list[dict[str, Any]]:
        """Load UI-ready message dicts for rendering a saved session in Streamlit."""
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
            if sess is None:
                return []
            rows = conn.execute(
                "SELECT role, content, status, response_language, recommended_resources_json "
                "FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        ui_msgs: list[dict[str, Any]] = []
        for r in rows:
            videos = [
                RecommendedVideo.model_validate(item)
                for item in json.loads(r["recommended_resources_json"] or "[]")
            ]
            ui_msgs.append(
                {
                    "role": r["role"],
                    "message_ar": r["content"],
                    "status": r["status"] or "answered",
                    "response_language": r["response_language"] or "ar",
                    "recommended_resources": videos,
                }
            )
        return ui_msgs

    def save_exchange(
        self,
        user_id: str,
        state: ConversationState,
        user_turn: ConversationTurn,
        assistant_turn: ConversationTurn,
        response_language: str = "ar",
    ) -> None:
        """Persist a user+assistant turn pair and update session title & persona metadata."""
        self.create_session(user_id=user_id, session_id=state.session_id)
        now = _utc_now_iso()
        videos_json = json.dumps(
            [v.model_dump() for v in assistant_turn.recommended_resources],
            ensure_ascii=False,
        )
        shown_kinds_json = json.dumps(state.shown_identity_kinds, ensure_ascii=False)

        with self._connect() as conn:
            existing_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ?",
                (state.session_id,),
            ).fetchone()["cnt"]

            if existing_count == 0:
                title = _truncate_title(user_turn.content_ar)
                conn.execute(
                    """
                    UPDATE sessions
                    SET title = ?, persona_introduced = ?, shown_identity_kinds = ?, updated_at = ?
                    WHERE session_id = ?
                    """,
                    (title, int(state.persona_introduced), shown_kinds_json, now, state.session_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE sessions
                    SET persona_introduced = ?, shown_identity_kinds = ?, updated_at = ?
                    WHERE session_id = ?
                    """,
                    (int(state.persona_introduced), shown_kinds_json, now, state.session_id),
                )

            conn.execute(
                """
                INSERT INTO messages(
                    session_id, role, content, status, response_language, recommended_resources_json, created_at
                ) VALUES (?, 'user', ?, NULL, ?, '[]', ?)
                """,
                (state.session_id, user_turn.content_ar, response_language, user_turn.timestamp),
            )
            conn.execute(
                """
                INSERT INTO messages(
                    session_id, role, content, status, response_language, recommended_resources_json, created_at
                ) VALUES (?, 'assistant', ?, ?, ?, ?, ?)
                """,
                (
                    state.session_id,
                    assistant_turn.content_ar,
                    assistant_turn.status,
                    response_language,
                    videos_json,
                    assistant_turn.timestamp,
                ),
            )

    def delete_session(self, user_id: str, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM sessions WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            )
