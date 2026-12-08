"""Parent ID deduplication, SQLite Docstore hydration, and budgeted context assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from langchain_core.documents import Document

from src.retrieval.hybrid_retriever import FusedChildCandidate
from src.storage.docstore import SQLiteDocstore


@dataclass
class HydratedParent:
    """Retrieved Parent Document paired with aggregated reranker confidence."""

    parent_id: str
    document: Document
    score: float
    matching_child_count: int


@dataclass
class RetrievalBundle:
    """Complete retrieval output passed to Answer Generation and Video Matcher."""

    parents: list[HydratedParent]
    context_text: str
    dominant_section_id: str | None
    top_reranker_score: float
    reranked_children: list[FusedChildCandidate]


class ParentHydrator:
    """Maps top reranked Children to deduplicated, token-budgeted Parent Documents."""

    def __init__(
        self,
        docstore: SQLiteDocstore,
        token_counter: Callable[[str], int],
        max_parents_default: int = 5,
        max_parents_expanded: int = 12,
        context_token_budget: int = 4500,
    ) -> None:
        self.docstore = docstore
        self.token_counter = token_counter
        self.max_parents_default = max_parents_default
        self.max_parents_expanded = max_parents_expanded
        self.context_token_budget = context_token_budget

    @staticmethod
    def _format_parent_block(parent: Document) -> str:
        """Render a Parent Document into an explicit, footnote-hydrated Arabic evidence block."""
        m = parent.metadata
        header_parts = [f"معرف المقطع: {m['parent_id']}", f"القسم: {m['section_title']}"]
        if m.get("subsection_title"):
            header_parts.append(f"القسم الفرعي: {m['subsection_title']}")
        header_parts.append(f"الموضوع: {m['retrieval_title']}")
        if m.get("original_title") and m["original_title"] != m["retrieval_title"]:
            header_parts.append(f"العنوان الأصلي في الكتاب: {m['original_title']}")
        header_parts.append(f"الصفحات: {m['source_page_start']}–{m['source_page_end']}")

        lines = ["=== مصدر من الكتاب (" + " | ".join(header_parts) + ") ===", parent.page_content]

        refs = m.get("references") or []
        if refs:
            lines.append("الحواشي المرتبطة:")
            for r in refs:
                lines.append(f"- {r['text']} (ص {r.get('source_page', m['source_page_start'])})")

        return "\n".join(lines)

    def hydrate(
        self,
        reranked_children: list[FusedChildCandidate],
        expand_list_budget: bool = True,
    ) -> RetrievalBundle:
        """Deduplicate Parent IDs via Max-Score, hydrate from Docstore, and assemble context."""
        if not reranked_children:
            return RetrievalBundle(
                parents=[],
                context_text="",
                dominant_section_id=None,
                top_reranker_score=0.0,
                reranked_children=[],
            )

        # Group by parent_id using Max-Score + bounded frequency tie-breaker
        grouped: dict[str, list[FusedChildCandidate]] = {}
        for child in reranked_children:
            grouped.setdefault(child.parent_id, []).append(child)

        scored_ids: list[tuple[str, float, int]] = []
        for pid, kids in grouped.items():
            max_score = max((k.rerank_score if k.rerank_score is not None else k.rrf_score) for k in kids)
            tie_bonus = min(0.06, 0.02 * (len(kids) - 1))
            scored_ids.append((pid, max_score + tie_bonus, len(kids)))

        scored_ids.sort(key=lambda item: item[1], reverse=True)
        top_score = max(
            (c.rerank_score if c.rerank_score is not None else c.rrf_score)
            for c in reranked_children
        )

        candidate_ids = [pid for pid, _, _ in scored_ids[:self.max_parents_expanded]]
        fetched_docs = self.docstore.mget(candidate_ids)

        selected_parents: list[HydratedParent] = []
        formatted_blocks: list[str] = []
        used_tokens = 0
        limit = self.max_parents_expanded if expand_list_budget else self.max_parents_default

        for (pid, agg_score, cnt), doc in zip(scored_ids[:self.max_parents_expanded], fetched_docs):
            if doc is None:
                continue
            block_str = self._format_parent_block(doc)
            block_tokens = self.token_counter(block_str)

            if len(selected_parents) >= self.max_parents_default:
                # Only expand beyond default 5 if compact and well within token budget
                if len(selected_parents) >= limit or used_tokens + block_tokens > self.context_token_budget:
                    break
            elif selected_parents and used_tokens + block_tokens > self.context_token_budget:
                break

            selected_parents.append(HydratedParent(
                parent_id=pid,
                document=doc,
                score=agg_score,
                matching_child_count=cnt,
            ))
            formatted_blocks.append(block_str)
            used_tokens += block_tokens

        dominant_section = (
            selected_parents[0].document.metadata.get("section_id")
            if selected_parents
            else None
        )

        return RetrievalBundle(
            parents=selected_parents,
            context_text="\n\n".join(formatted_blocks),
            dominant_section_id=dominant_section,
            top_reranker_score=float(top_score),
            reranked_children=reranked_children,
        )
