"""XLM-RoBERTa token-aware Child Chunker preserving atomic Quranic, Hadith, and poem units."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from transformers import AutoTokenizer


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟؛\n])\s+")
_PROTECTED_TYPES = {"quran_verse", "hadith", "athar", "scholarly_quote", "poem"}


class ChildChunker:
    """Split Parent Documents into BGE-M3-aligned Child Chunks with hierarchy headers."""

    def __init__(
        self,
        tokenizer_path: Path,
        intact_max_tokens: int = 450,
        target_tokens: int = 350,
        overlap_tokens: int = 50,
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_path),
            local_files_only=True,
        )
        self.intact_max_tokens = intact_max_tokens
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens

    def count_tokens(self, text: str) -> int:
        """Count subword tokens using the local BGE-M3 XLM-R tokenizer."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    @staticmethod
    def _build_header(meta: dict[str, Any]) -> str:
        parts = [f"القسم: {meta['section_title']}"]
        if meta.get("subsection_title"):
            parts.append(f"الفرع: {meta['subsection_title']}")
        parts.append(f"الموضوع: {meta['retrieval_title']}")
        parts.append(f"ص {meta['source_page_start']}-{meta['source_page_end']}")
        return "[" + " | ".join(parts) + "]"

    def _split_long_prose(self, unit_text: str, max_body_tokens: int) -> list[str]:
        """Split an oversized prose block on Arabic sentence boundaries without touching verses."""
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit_text) if s.strip()]
        if len(sentences) <= 1:
            return [unit_text]

        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for sent in sentences:
            sent_tokens = self.count_tokens(sent)
            if current and current_tokens + sent_tokens > max_body_tokens:
                chunks.append(" ".join(current))
                # Apply bounded overlap from tail of previous chunk
                overlap: list[str] = []
                ov_tokens = 0
                for prev_s in reversed(current):
                    t = self.count_tokens(prev_s)
                    if ov_tokens + t <= self.overlap_tokens:
                        overlap.insert(0, prev_s)
                        ov_tokens += t
                    else:
                        break
                current = overlap + [sent]
                current_tokens = sum(self.count_tokens(s) for s in current)
            else:
                current.append(sent)
                current_tokens += sent_tokens

        if current:
            chunks.append(" ".join(current))
        return chunks

    def chunk_parents(self, parents: list[Document]) -> list[Document]:
        """Generate Child Documents linked by `parent_id` with scalar ChromaDB-safe metadata."""
        all_children: list[Document] = []

        for parent in parents:
            meta = parent.metadata
            header = self._build_header(meta)
            header_tokens = self.count_tokens(header)
            units: list[dict[str, Any]] = meta.get("units", [])
            raw_body = "\n".join(u["text"] for u in units)

            # Fast path: keep intact if total Parent fits within intact_max_tokens
            if header_tokens + self.count_tokens(raw_body) <= self.intact_max_tokens:
                child_id = f"{meta['parent_id']}_CH_01"
                all_children.append(self._build_child_doc(
                    child_id=child_id,
                    text=f"{header}\n{raw_body}",
                    parent_meta=meta,
                    chunk_index=1,
                    page_start=meta["source_page_start"],
                    page_end=meta["source_page_end"],
                    block_ids=meta["block_ids"],
                    block_types=meta["block_types"],
                ))
                continue

            # Expand oversized prose units only; keep verses/hadith/athar/poems atomic
            expanded_units: list[dict[str, Any]] = []
            max_body_budget = max(120, self.target_tokens - header_tokens)
            for u in units:
                if (
                    u["primary_type"] not in _PROTECTED_TYPES
                    and "﴿" not in u["text"]
                    and self.count_tokens(u["text"]) > self.intact_max_tokens - header_tokens
                ):
                    for part in self._split_long_prose(u["text"], max_body_budget):
                        expanded_units.append({**u, "text": part})
                else:
                    expanded_units.append(u)

            # Pack atomic/expanded units up to target_tokens
            packed_groups: list[list[dict[str, Any]]] = []
            cur_group: list[dict[str, Any]] = []
            cur_tokens = header_tokens

            for u in expanded_units:
                utok = self.count_tokens(u["text"])
                if cur_group and cur_tokens + utok > self.target_tokens and cur_tokens > header_tokens + 80:
                    packed_groups.append(cur_group)
                    cur_group = [u]
                    cur_tokens = header_tokens + utok
                else:
                    cur_group.append(u)
                    cur_tokens += utok

            if cur_group:
                packed_groups.append(cur_group)

            for idx, grp in enumerate(packed_groups, start=1):
                body = "\n".join(u["text"] for u in grp)
                child_id = f"{meta['parent_id']}_CH_{idx:02d}"
                blk_ids = list(dict.fromkeys(bid for u in grp for bid in u["block_ids"]))
                blk_types = list(dict.fromkeys(bt for u in grp for bt in u["block_types"]))
                p_start = min(u["page_start"] for u in grp)
                p_end = max(u["page_end"] for u in grp)
                all_children.append(self._build_child_doc(
                    child_id=child_id,
                    text=f"{header}\n{body}",
                    parent_meta=meta,
                    chunk_index=idx,
                    page_start=p_start,
                    page_end=p_end,
                    block_ids=blk_ids,
                    block_types=blk_types,
                ))

        return all_children

    @staticmethod
    def _build_child_doc(
        *,
        child_id: str,
        text: str,
        parent_meta: dict[str, Any],
        chunk_index: int,
        page_start: int,
        page_end: int,
        block_ids: list[str],
        block_types: list[str],
    ) -> Document:
        """Build Child Document with ChromaDB-compatible scalar metadata."""
        return Document(
            page_content=text,
            metadata={
                "child_id": child_id,
                "parent_id": parent_meta["parent_id"],
                "book_id": parent_meta["book_id"],
                "section_id": parent_meta["section_id"],
                "section_title": parent_meta["section_title"],
                "subsection_id": parent_meta.get("subsection_id") or "",
                "subsection_title": parent_meta.get("subsection_title") or "",
                "topic_id": parent_meta.get("topic_id") or "",
                "original_title": parent_meta["original_title"],
                "retrieval_title": parent_meta["retrieval_title"],
                "source_order": int(parent_meta["source_order"]),
                "chunk_index": chunk_index,
                "source_page_start": int(page_start),
                "source_page_end": int(page_end),
                "block_ids_csv": ",".join(block_ids),
                "block_types_csv": ",".join(block_types),
                "reference_ids_csv": ",".join(parent_meta.get("reference_ids", [])),
            },
        )
