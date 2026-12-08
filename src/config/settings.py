"""Centralized application settings and static JSON config loaders."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppIdentity(BaseModel):
    """Configurable application branding and developer attribution metadata."""

    app_name_ar: str
    app_name_en: str
    app_subtitle_ar: str
    developer_attribution: str
    linkedin_url: str
    github_url: str
    telegram_url: str = "https://t.me/altawhid_n"
    github_label: str = "GitHub (Open Source)"


class VideoCatalogEntry(BaseModel):
    """Static metadata for one of the six predefined educational YouTube videos."""

    video_id: str
    topic_key: str
    title: str
    speaker: str
    duration: str
    description: str
    url: str
    topics: list[str] = Field(default_factory=list)
    scope_note_ar: str | None = None


class Settings(BaseSettings):
    """Application settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary OpenAI-compatible LLM credentials & models (Deploy.com)
    query_llm_api_key: str = ""
    query_llm_model: str = "zai-org/glm-5.3-flash"
    query_llm_base_url: str = "https://api-sf1.deploy.com/api/v1"

    generation_llm_api_key: str = ""
    generation_llm_model: str = "zai-org/glm-5.3-flash"
    generation_llm_base_url: str = "https://api-sf1.deploy.com/api/v1"
    generation_llm_fallback_base_url: str = "https://api-va1.deploy.com/api/v1"

    # Legacy / Optional Gemini API credentials & models
    gemini_query_api_key: str = ""
    gemini_generation_api_key: str = ""
    gemini_query_model: str = "gemini-3.1-flash-lite"
    gemini_generation_model: str = "gemini-3.8-flash"

    # Local embedding & reranker models
    embedding_model_path: Path = PROJECT_ROOT / "embedding-models" / "bge-m3"
    reranker_model_path: Path = PROJECT_ROOT / "rerankers" / "BGE-Reranker-v2-M3"
    model_device: Literal["auto", "cuda", "cpu"] = "auto"
    model_dtype: Literal["float16", "float32", "auto"] = "float16"

    # Corpus & persistent storage paths
    book_json_path: Path = PROJECT_ROOT / "DataSet" / "book_structure_repaired.json"
    chroma_persist_dir: Path = PROJECT_ROOT / "storage" / "chroma_db"
    chroma_collection_name: str = "tawhid_book_children_bge_m3"
    parent_docstore_path: Path = PROJECT_ROOT / "storage" / "parent_docstore.sqlite"
    bm25_index_path: Path = PROJECT_ROOT / "storage" / "bm25_index.json"

    # Static configuration files
    video_catalog_path: Path = PROJECT_ROOT / "config" / "educational_videos.json"
    app_identity_path: Path = PROJECT_ROOT / "config" / "app_identity.json"

    # Chunking defaults (measured in local BGE-M3 XLM-R tokens)
    child_intact_max_tokens: int = 450
    child_target_tokens: int = 350
    child_overlap_tokens: int = 50

    # Retrieval, fusion & reranking defaults
    dense_top_k: int = 8
    bm25_top_k: int = 7
    rrf_k: int = 60
    rrf_dense_weight: float = 1.0
    rrf_bm25_weight: float = 1.3
    rerank_candidates: int = 8
    rerank_max_length: int = 512
    rerank_top_children: int = 6
    max_parents_default: int = 4
    max_parents_expanded: int = 7
    context_token_budget: int = 3200

    # Clarification, history & video state-machine thresholds
    max_clarification_rounds: int = 1
    history_window_turns: int = 6
    debate_loop_turn_threshold: int = 10
    knowledge_limitation_score_threshold: float = 0.60

    # Logging
    log_level: str = "INFO"

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths against the project root."""
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()


@lru_cache(maxsize=1)
def load_app_identity(identity_path: str | None = None) -> AppIdentity:
    """Load application identity and developer attribution metadata from JSON."""
    settings = get_settings()
    path = Path(identity_path) if identity_path else settings.resolve_path(settings.app_identity_path)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return AppIdentity(**data)


@lru_cache(maxsize=1)
def load_video_catalog(catalog_path: str | None = None) -> list[VideoCatalogEntry]:
    """Load the static six-video YouTube recommendation catalog."""
    settings = get_settings()
    path = Path(catalog_path) if catalog_path else settings.resolve_path(settings.video_catalog_path)
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return [VideoCatalogEntry(**item) for item in raw_items]
