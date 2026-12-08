"""Repair-aware loader for DataSet/book_structure_repaired.json producing 47 Parent Documents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.retrieval.arabic_normalizer import clean_display_text


_ORNAMENT_RE = re.compile(r"^!\[ornament:.*\]\(.*\)$", re.IGNORECASE)


_BLOCK_TYPE_LABELS_AR: dict[str, str] = {
    "quran_verse": "نص قرآني",
    "hadith": "حديث نبوي",
    "athar": "أثر",
    "scholarly_quote": "نقل علمي",
    "explanation": "شرح المؤلف",
    "paragraph": "تمهيد وبيان",
    "numbered_item": "تعداد",
    "poem": "أبيات شعرية",
}


def _is_retrievable_block(block: dict[str, Any]) -> bool:
    """Exclude front matter and non-textual Markdown ornament blocks."""
    if block.get("exclude_from_retrieval", False):
        return False
    text = str(block.get("text", "")).strip()
    if not text or _ORNAMENT_RE.match(text):
        return False
    return True


def _resolve_references(block_list: list[dict[str, Any]], ref_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect deduplicated resolved footnote objects in order of appearance."""
    seen: set[str] = set()
    resolved: list[dict[str, Any]] = []
    for blk in block_list:
        for ref_id in blk.get("reference_ids") or []:
            if ref_id not in seen and ref_id in ref_map:
                seen.add(ref_id)
                ref = ref_map[ref_id]
                resolved.append({
                    "reference_id": ref_id,
                    "reference_number": ref.get("reference_number"),
                    "text": str(ref.get("text", "")).strip(),
                    "source_page": ref.get("source_page"),
                })
    return resolved


def _build_logical_units(
    node_id: str,
    blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Coalesce broken line/verse/poem blocks cleanly while preserving exact block_id lineage."""
    sorted_blocks = sorted(blocks, key=lambda b: int(b.get("order", 0)))

    # SEC_04 has known line-broken verses (#8-#17) and split sentences (#3-#4, #5-#6, #19-#20)
    if node_id == "SEC_04":
        groups: list[list[dict[str, Any]]] = []
        i = 0
        while i < len(sorted_blocks):
            blk = sorted_blocks[i]
            order = int(blk.get("order", 0))
            if order == 3 and i + 1 < len(sorted_blocks) and int(sorted_blocks[i + 1].get("order", 0)) == 4:
                groups.append([blk, sorted_blocks[i + 1]])
                i += 2
            elif order == 5 and i + 1 < len(sorted_blocks) and int(sorted_blocks[i + 1].get("order", 0)) == 6:
                groups.append([blk, sorted_blocks[i + 1]])
                i += 2
            elif order == 7:
                # Merge #7 through #17 (line-broken Quranic proofs) into one continuous unit
                verse_run = [blk]
                j = i + 1
                while j < len(sorted_blocks) and 8 <= int(sorted_blocks[j].get("order", 0)) <= 17:
                    verse_run.append(sorted_blocks[j])
                    j += 1
                groups.append(verse_run)
                i = j
            elif order == 19 and i + 1 < len(sorted_blocks) and int(sorted_blocks[i + 1].get("order", 0)) == 20:
                groups.append([blk, sorted_blocks[i + 1]])
                i += 2
            else:
                groups.append([blk])
                i += 1

        units: list[dict[str, Any]] = []
        for grp in groups:
            joined_text = " ".join(clean_display_text(str(b["text"])) for b in grp)
            units.append({
                "text": joined_text,
                "block_ids": [b["block_id"] for b in grp],
                "block_types": list(dict.fromkeys(str(b["block_type"]) for b in grp)),
                "primary_type": str(grp[0]["block_type"]),
                "page_start": min(int(b["source_page_start"]) for b in grp if b.get("source_page_start") is not None),
                "page_end": max(int(b["source_page_end"]) for b in grp if b.get("source_page_end") is not None),
            })
        return units

    # SEC_05 has a 4-line poem split across orders 5..9
    if node_id == "SEC_05":
        units = []
        i = 0
        while i < len(sorted_blocks):
            blk = sorted_blocks[i]
            order = int(blk.get("order", 0))
            if order == 5:
                poem_run = [blk]
                j = i + 1
                while j < len(sorted_blocks) and 6 <= int(sorted_blocks[j].get("order", 0)) <= 9:
                    poem_run.append(sorted_blocks[j])
                    j += 1
                poem_lines = [clean_display_text(str(b["text"])) for b in poem_run]
                units.append({
                    "text": "\n".join(poem_lines),
                    "block_ids": [b["block_id"] for b in poem_run],
                    "block_types": ["poem"],
                    "primary_type": "poem",
                    "page_start": min(int(b["source_page_start"]) for b in poem_run if b.get("source_page_start") is not None),
                    "page_end": max(int(b["source_page_end"]) for b in poem_run if b.get("source_page_end") is not None),
                })
                i = j
            else:
                units.append({
                    "text": clean_display_text(str(blk["text"])),
                    "block_ids": [blk["block_id"]],
                    "block_types": [str(blk["block_type"])],
                    "primary_type": str(blk["block_type"]),
                    "page_start": int(blk["source_page_start"]),
                    "page_end": int(blk["source_page_end"]),
                })
                i += 1
        return units

    return [
        {
            "text": clean_display_text(str(b["text"])),
            "block_ids": [b["block_id"]],
            "block_types": [str(b["block_type"])],
            "primary_type": str(b["block_type"]),
            "page_start": int(b["source_page_start"]),
            "page_end": int(b["source_page_end"]),
        }
        for b in sorted_blocks
    ]


def _make_parent_document(
    *,
    parent_id: str,
    book_meta: dict[str, Any],
    section_id: str,
    section_title: str,
    subsection_id: str | None,
    subsection_title: str | None,
    topic_id: str | None,
    original_title: str,
    retrieval_title: str,
    source_order: int,
    raw_blocks: list[dict[str, Any]],
    logical_units: list[dict[str, Any]],
    ref_map: dict[str, dict[str, Any]],
) -> Document:
    """Assemble a single Parent Document with complete lineage, block units, and footnotes."""
    resolved_refs = _resolve_references(raw_blocks, ref_map)
    all_block_ids = [bid for u in logical_units for bid in u["block_ids"]]
    all_block_types = list(dict.fromkeys(bt for u in logical_units for bt in u["block_types"]))
    page_start = min(u["page_start"] for u in logical_units)
    page_end = max(u["page_end"] for u in logical_units)

    formatted_lines = []
    for u in logical_units:
        label = _BLOCK_TYPE_LABELS_AR.get(u["primary_type"], u["primary_type"])
        formatted_lines.append(f"[{label}] {u['text']}")
    page_content = "\n".join(formatted_lines)

    metadata: dict[str, Any] = {
        "parent_id": parent_id,
        "book_id": book_meta["book_id"],
        "book_title": book_meta["title"],
        "book_author": book_meta["author"],
        "section_id": section_id,
        "section_title": section_title,
        "subsection_id": subsection_id,
        "subsection_title": subsection_title,
        "topic_id": topic_id,
        "original_title": original_title,
        "retrieval_title": retrieval_title,
        "source_order": source_order,
        "source_page_start": page_start,
        "source_page_end": page_end,
        "block_ids": all_block_ids,
        "block_types": all_block_types,
        "reference_ids": [r["reference_id"] for r in resolved_refs],
        "references": resolved_refs,
        "units": logical_units,
    }
    return Document(page_content=page_content, metadata=metadata)


def load_parent_documents(book_json_path: Path) -> list[Document]:
    """Parse book_structure_repaired.json into the 47 hierarchical Parent Documents."""
    data: dict[str, Any] = json.loads(book_json_path.read_text(encoding="utf-8"))
    book_meta = {
        "book_id": data["book_id"],
        "title": data["title"],
        "author": data["author"],
    }
    ref_map: dict[str, dict[str, Any]] = {
        r["reference_id"]: r for r in data.get("references", [])
    }

    parents: list[Document] = []
    seq_order = 0

    for sec in sorted(data["root"].get("children", []), key=lambda s: int(s.get("order", 0))):
        sec_id = sec["node_id"]
        sec_title = str(sec["title"]).strip()
        sec_blocks = [b for b in sec.get("content_blocks", []) if _is_retrievable_block(b)]
        children = sorted(sec.get("children", []), key=lambda c: int(c.get("order", 0)))

        # SEC_01: Single cohesive section
        if sec_id == "SEC_01":
            seq_order += 1
            units = _build_logical_units(sec_id, sec_blocks)
            parents.append(_make_parent_document(
                parent_id="PARENT_SEC_01",
                book_meta=book_meta,
                section_id=sec_id,
                section_title=sec_title,
                subsection_id=None,
                subsection_title=None,
                topic_id=None,
                original_title=sec_title,
                retrieval_title=sec_title,
                source_order=seq_order,
                raw_blocks=sec_blocks,
                logical_units=units,
                ref_map=ref_map,
            ))
            continue

        # SEC_02: 2 subsections, each with intro blocks + topic children
        if sec_id == "SEC_02":
            for sub in children:
                sub_id = sub["node_id"]
                sub_title = str(sub["title"]).strip()
                sub_blocks = [b for b in sub.get("content_blocks", []) if _is_retrievable_block(b)]
                if sub_blocks:
                    seq_order += 1
                    units = _build_logical_units(sub_id, sub_blocks)
                    parents.append(_make_parent_document(
                        parent_id=f"PARENT_{sub_id}_INTRO",
                        book_meta=book_meta,
                        section_id=sec_id,
                        section_title=sec_title,
                        subsection_id=sub_id,
                        subsection_title=sub_title,
                        topic_id=None,
                        original_title=sub_title,
                        retrieval_title=f"مقدمة {sub_title}",
                        source_order=seq_order,
                        raw_blocks=sub_blocks,
                        logical_units=units,
                        ref_map=ref_map,
                    ))
                for topic in sorted(sub.get("children", []), key=lambda t: int(t.get("order", 0))):
                    t_id = topic["node_id"]
                    orig = str(topic.get("title", "")).strip()
                    retr = str(topic.get("display_title", "")).strip() or orig
                    t_blocks = [b for b in topic.get("content_blocks", []) if _is_retrievable_block(b)]
                    if t_blocks:
                        seq_order += 1
                        units = _build_logical_units(t_id, t_blocks)
                        parents.append(_make_parent_document(
                            parent_id=f"PARENT_{t_id}",
                            book_meta=book_meta,
                            section_id=sec_id,
                            section_title=sec_title,
                            subsection_id=sub_id,
                            subsection_title=sub_title,
                            topic_id=t_id,
                            original_title=orig,
                            retrieval_title=retr,
                            source_order=seq_order,
                            raw_blocks=t_blocks,
                            logical_units=units,
                            ref_map=ref_map,
                        ))
            continue

        # SEC_04: Unheaded section -> 4 semantic group Parents
        if sec_id == "SEC_04":
            sec4_specs = [
                ("PARENT_SEC_04_GRP_01", "وجوب فهم مدلول لا إله إلا الله والعمل به", (1, 4)),
                ("PARENT_SEC_04_GRP_02", "معنى لا إله إلا الله لغة وشرعًا (النفي والإثبات)", (5, 6)),
                ("PARENT_SEC_04_GRP_03", "الأدلة القرآنية على مدلول لا إله إلا الله", (7, 18)),
                ("PARENT_SEC_04_GRP_04", "الرد على الاكتفاء بمجرد اللفظ وخلاصة المعنى", (19, 21)),
            ]
            for grp_id, grp_title, (ord_lo, ord_hi) in sec4_specs:
                grp_blocks = [b for b in sec_blocks if ord_lo <= int(b.get("order", 0)) <= ord_hi]
                if grp_blocks:
                    seq_order += 1
                    units = _build_logical_units(sec_id, grp_blocks)
                    parents.append(_make_parent_document(
                        parent_id=grp_id,
                        book_meta=book_meta,
                        section_id=sec_id,
                        section_title=sec_title,
                        subsection_id=None,
                        subsection_title=None,
                        topic_id=None,
                        original_title=sec_title,
                        retrieval_title=grp_title,
                        source_order=seq_order,
                        raw_blocks=grp_blocks,
                        logical_units=units,
                        ref_map=ref_map,
                    ))
            continue

        # SEC_03 & SEC_05: pre-topic intro -> topic nodes -> post-topic conclusion
        pre_cutoff = 15 if sec_id == "SEC_03" else 10
        pre_blocks = [b for b in sec_blocks if int(b.get("order", 0)) <= pre_cutoff]
        post_blocks = [b for b in sec_blocks if int(b.get("order", 0)) > pre_cutoff]

        if pre_blocks:
            seq_order += 1
            units = _build_logical_units(sec_id, pre_blocks)
            parents.append(_make_parent_document(
                parent_id=f"PARENT_{sec_id}_INTRO",
                book_meta=book_meta,
                section_id=sec_id,
                section_title=sec_title,
                subsection_id=None,
                subsection_title=None,
                topic_id=None,
                original_title=sec_title,
                retrieval_title=f"تمهيد وإجمال {sec_title}",
                source_order=seq_order,
                raw_blocks=pre_blocks,
                logical_units=units,
                ref_map=ref_map,
            ))

        for topic in children:
            t_id = topic["node_id"]
            orig = str(topic.get("title", "")).strip()
            retr = str(topic.get("display_title", "")).strip() or orig
            t_blocks = [b for b in topic.get("content_blocks", []) if _is_retrievable_block(b)]
            if t_blocks:
                seq_order += 1
                units = _build_logical_units(t_id, t_blocks)
                parents.append(_make_parent_document(
                    parent_id=f"PARENT_{t_id}",
                    book_meta=book_meta,
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection_id=None,
                    subsection_title=None,
                    topic_id=t_id,
                    original_title=orig,
                    retrieval_title=retr,
                    source_order=seq_order,
                    raw_blocks=t_blocks,
                    logical_units=units,
                    ref_map=ref_map,
                ))

        if post_blocks:
            seq_order += 1
            units = _build_logical_units(sec_id, post_blocks)
            parents.append(_make_parent_document(
                parent_id=f"PARENT_{sec_id}_OUTRO",
                book_meta=book_meta,
                section_id=sec_id,
                section_title=sec_title,
                subsection_id=None,
                subsection_title=None,
                topic_id=None,
                original_title=sec_title,
                retrieval_title=f"خاتمة وتنبيه حول {sec_title}",
                source_order=seq_order,
                raw_blocks=post_blocks,
                logical_units=units,
                ref_map=ref_map,
            ))

    return parents
