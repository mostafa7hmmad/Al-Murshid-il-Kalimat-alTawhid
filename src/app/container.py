"""Singleton dependency container loading local models, persistent stores, and Gemini chains."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.chains.clarifier import ClarificationChain
from src.chains.generator import AnswerGenerationChain
from src.chains.llm_factory import create_answer_generator_llm, create_query_clarifier_llm
from src.config.settings import Settings, get_settings, load_app_identity, load_video_catalog
from src.ingestion.chunker import ChildChunker
from src.recommendations.video_matcher import VideoRecommendationStateMachine
from src.retrieval.hybrid_retriever import HybridRRFRetriever
from src.retrieval.hydrator import ParentHydrator
from src.retrieval.reranker import LocalBGEReranker
from src.storage.bm25_store import BM25ChildStore
from src.storage.chat_history_store import ChatHistoryStore
from src.storage.chroma_store import ChromaChildStore, build_local_bge_m3_embeddings
from src.storage.docstore import SQLiteDocstore


@dataclass
class AppContainer:
    """Holds initialized models, indexes, chains, and deterministic matchers."""

    settings: Settings
    hybrid_retriever: HybridRRFRetriever
    reranker: LocalBGEReranker
    hydrator: ParentHydrator
    clarifier: ClarificationChain | None
    generator: AnswerGenerationChain | None
    video_matcher: VideoRecommendationStateMachine
    chat_history_store: ChatHistoryStore | None = None
    llm_init_error: str | None = None

    @classmethod
    def build(cls, settings: Settings | None = None, require_llms: bool = False) -> "AppContainer":
        cfg = settings or get_settings()
        emb_path = cfg.resolve_path(cfg.embedding_model_path)
        rerank_path = cfg.resolve_path(cfg.reranker_model_path)
        chroma_dir = cfg.resolve_path(cfg.chroma_persist_dir)
        docstore_path = cfg.resolve_path(cfg.parent_docstore_path)
        bm25_path = cfg.resolve_path(cfg.bm25_index_path)

        embeddings = build_local_bge_m3_embeddings(
            model_path=emb_path,
            device_cfg=cfg.model_device,
            dtype_cfg=cfg.model_dtype,
        )
        chroma_store = ChromaChildStore(
            persist_dir=chroma_dir,
            collection_name=cfg.chroma_collection_name,
            embeddings=embeddings,
        )
        bm25_store = BM25ChildStore(bm25_path)
        bm25_store.load()
        docstore = SQLiteDocstore(docstore_path)
        chat_history_store = ChatHistoryStore(cfg.resolve_path(Path("storage/chat_history.sqlite")))
        chunker = ChildChunker(tokenizer_path=emb_path)

        hybrid = HybridRRFRetriever(
            chroma_store=chroma_store,
            bm25_store=bm25_store,
            dense_top_k=cfg.dense_top_k,
            bm25_top_k=cfg.bm25_top_k,
            rrf_k=cfg.rrf_k,
            dense_weight=cfg.rrf_dense_weight,
            bm25_weight=cfg.rrf_bm25_weight,
        )
        reranker = LocalBGEReranker(
            model_path=rerank_path,
            max_length=cfg.rerank_max_length,
            device_cfg=cfg.model_device,
            dtype_cfg=cfg.model_dtype,
        )
        hydrator = ParentHydrator(
            docstore=docstore,
            token_counter=chunker.count_tokens,
            max_parents_default=cfg.max_parents_default,
            max_parents_expanded=cfg.max_parents_expanded,
            context_token_budget=cfg.context_token_budget,
        )

        video_catalog = load_video_catalog()
        video_matcher = VideoRecommendationStateMachine(
            catalog=video_catalog,
            debate_turn_threshold=cfg.debate_loop_turn_threshold,
            knowledge_limitation_threshold=cfg.knowledge_limitation_score_threshold,
        )

        clarifier: ClarificationChain | None = None
        generator: AnswerGenerationChain | None = None
        llm_err: str | None = None
        try:
            q_llm = create_query_clarifier_llm(cfg)
            g_llm = create_answer_generator_llm(cfg)
            clarifier = ClarificationChain(
                q_llm,
                max_rounds=cfg.max_clarification_rounds,
                history_window=cfg.history_window_turns,
            )
            generator = AnswerGenerationChain(
                g_llm,
                history_window=cfg.history_window_turns,
            )
        except Exception as exc:
            llm_err = str(exc)
            if require_llms:
                raise

        # Pre-warm app identity cache & local GPU kernels
        load_app_identity()
        try:
            embeddings.embed_query("بسم الله")
            reranker.model.predict([("بسم الله", "بسم الله")], show_progress_bar=False)
        except Exception:
            pass

        return cls(
            settings=cfg,
            hybrid_retriever=hybrid,
            reranker=reranker,
            hydrator=hydrator,
            clarifier=clarifier,
            generator=generator,
            video_matcher=video_matcher,
            chat_history_store=chat_history_store,
            llm_init_error=llm_err,
        )
