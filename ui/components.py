"""Gemini-inspired UI components with surgical RTL/LTR Markdown-to-HTML rendering."""

from __future__ import annotations

import html
import re
import time
from typing import Literal

import streamlit as st
from markdown_it import MarkdownIt

from src.config.settings import AppIdentity
from src.language.domain_guard import detect_query_language
from src.schemas.models import RecommendedVideo


_MD_RENDERER = MarkdownIt("commonmark", {"html": False, "breaks": True, "linkify": False}).enable("table")

_TAG_SPLIT_RE = re.compile(r"(<[^>]+>)")
_QURAN_SPAN_RE = re.compile(r"(﴿[^﴾]+﴾)")
_LATIN_RUN_RE = re.compile(r"([A-Za-z][A-Za-z0-9_\-\./]*(?:\s+[A-Za-z0-9_\-\./]+)*)")
_ARABIC_RUN_RE = re.compile(r"([\u0600-\u06FF][\u0600-\u06FF\s\u064B-\u065F\u0670،؛؟]*)")

_GEMINI_SPARKLE_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M12 2L14.4 9.6L22 12L14.4 14.4L12 22L9.6 14.4L2 12L9.6 9.6L12 2Z" '
    'fill="url(#gemGrad)"/>'
    '<defs><linearGradient id="gemGrad" x1="2" y1="2" x2="22" y2="22" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#4285F4"/><stop offset="0.5" stop-color="#9B72CB"/><stop offset="1" stop-color="#D96570"/>'
    '</linearGradient></defs></svg>'
)

_LINKEDIN_SVG = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
    '<path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26'
    'c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75'
    'M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68'
    'm1.39 9.94v-8.37H5.5v8.37h2.77Z"/></svg>'
)

_GITHUB_SVG = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
    '<path d="M12 2A10 10 0 0 0 2 12c0 4.42 2.87 8.17 6.84 9.5.5.08.66-.23.66-.5v-1.69c-2.77.6-3.36-1.34-3.36-1.34'
    '-.46-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.87 1.52 2.34 1.07 2.91.83'
    '.09-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.92 0-1.11.38-2 1.03-2.71-.1-.25-.45-1.29.1-2.64 '
    '0 0 .84-.27 2.75 1.02.79-.22 1.65-.33 2.5-.33.85 0 1.71.11 2.5.33 1.91-1.29 2.75-1.02 2.75-1.02'
    '.55 1.35.2 2.39.1 2.64.65.71 1.03 1.6 1.03 2.71 0 3.82-2.34 4.66-4.57 4.91.36.31.69.92.69 1.85V21'
    'c0 .27.16.59.67.5C19.14 20.16 22 16.42 22 12A10 10 0 0 0 12 2Z"/></svg>'
)

_TELEGRAM_SVG = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
    '<path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm4.64 6.8c-.15 1.58-.8 5.42-1.13 7.19'
    '-.14.75-.42 1-.68 1.03-.58.05-1.02-.38-1.58-.75-.88-.58-1.38-.94-2.23-1.5-.99-.65-.35-1.01.22-1.59'
    '.15-.15 2.71-2.48 2.76-2.69a.2.2 0 0 0-.05-.18c-.06-.05-.14-.03-.21-.02-.09.02-1.49.95-4.22 2.79'
    '-.4.27-.76.41-1.08.4-.36-.01-1.04-.2-1.55-.37-.63-.2-1.12-.31-1.08-.66.02-.18.27-.36.74-.55'
    ' 2.92-1.27 4.86-2.11 5.83-2.51 2.78-1.16 3.35-1.36 3.73-1.36.08 0 .27.02.39.12.1.08.13.19.14.27'
    '-.01.06.01.24 0 .38z"/></svg>'
)


_YOUTUBE_PLAY_SVG = (
    '<svg width="56" height="40" viewBox="0 0 68 48" aria-hidden="true">'
    '<path d="M66.52 7.74c-.78-2.93-2.49-5.41-5.42-6.19C55.79.13 34 0 34 0S12.21.13 6.9 1.55'
    'c-2.93.78-4.63 3.26-5.42 6.19C.06 13.05 0 24 0 24s.06 10.95 1.48 16.26'
    'c.78 2.93 2.49 5.41 5.42 6.19C12.21 47.87 34 48 34 48s21.79-.13 27.1-1.55'
    'c2.93-.78 4.64-3.26 5.42-6.19C67.94 34.95 68 24 68 24s-.06-10.95-1.48-16.26z" fill="#FF0000"/>'
    '<path d="M45 24L27 14v20" fill="#FFFFFF"/></svg>'
)

_YOUTUBE_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|embed/|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})"
)


def extract_youtube_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from standard YouTube URLs."""
    match = _YOUTUBE_ID_RE.search(url or "")
    return match.group(1) if match else None


def build_video_card_html(vid: RecommendedVideo) -> str:
    """Build a single-line clickable YouTube preview card (no leading spaces that break Markdown HTML)."""
    title = html.escape(vid.title)
    speaker = html.escape(vid.speaker)
    duration = html.escape(vid.duration)
    url = html.escape(vid.url, quote=True)
    yt_id = extract_youtube_id(vid.url)

    thumb_html = ""
    if yt_id:
        thumb_url = f"https://img.youtube.com/vi/{yt_id}/hqdefault.jpg"
        thumb_html = (
            '<div class="gem-yt-thumb-wrap">'
            f'<img class="gem-yt-thumb" src="{thumb_url}" alt="{title}" loading="lazy"/>'
            f'<div class="gem-yt-play">{_YOUTUBE_PLAY_SVG}</div>'
            f'<span class="gem-yt-duration" dir="ltr">{duration}</span>'
            '</div>'
        )

    scope_html = (
        f'<div class="gem-yt-scope">{html.escape(vid.scope_note_ar)}</div>'
        if vid.scope_note_ar
        else ""
    )

    return (
        f'<a class="gem-yt-card" href="{url}" target="_blank" rel="noopener noreferrer">'
        f'{thumb_html}'
        '<div class="gem-yt-body">'
        f'<div class="gem-yt-title">{title}</div>'
        f'<div class="gem-yt-meta">{speaker} &nbsp;•&nbsp; <bdi dir="ltr">{duration}</bdi></div>'
        f'{scope_html}'
        '<div class="gem-yt-cta">مشاهدة الدرس على يوتيوب ↗</div>'
        '</div>'
        '</a>'
    )


def render_bidi_markdown_html(text: str, lang: Literal["ar", "en"] | None = None) -> str:
    """Convert Markdown text into direction-isolated HTML with safe <bdi> and Quranic verse spans."""
    resolved_lang = lang or detect_query_language(text)
    raw_html = _MD_RENDERER.render(text or "")

    # Post-process only text nodes outside HTML tags
    parts = _TAG_SPLIT_RE.split(raw_html)
    processed: list[str] = []
    for part in parts:
        if not part or part.startswith("<"):
            processed.append(part)
            continue
        segment = _QURAN_SPAN_RE.sub(r'<span class="gem-quran" dir="rtl">\1</span>', part)
        if resolved_lang == "ar":
            # Isolate embedded English runs safely without touching HTML tags just inserted
            sub_parts = _TAG_SPLIT_RE.split(segment)
            out_sub: list[str] = []
            for sp in sub_parts:
                if not sp or sp.startswith("<"):
                    out_sub.append(sp)
                else:
                    out_sub.append(_LATIN_RUN_RE.sub(r'<bdi dir="ltr">\1</bdi>', sp))
            segment = "".join(out_sub)
        else:
            sub_parts = _TAG_SPLIT_RE.split(segment)
            out_sub = []
            for sp in sub_parts:
                if not sp or sp.startswith("<"):
                    out_sub.append(sp)
                else:
                    out_sub.append(_ARABIC_RUN_RE.sub(r'<bdi dir="rtl">\1</bdi>', sp))
            segment = "".join(out_sub)
        processed.append(segment)

    direction = "rtl" if resolved_lang == "ar" else "ltr"
    return f'<div class="gem-prose" dir="{direction}">{"".join(processed)}</div>'


def render_top_bar(identity: AppIdentity) -> bool:
    """Render extreme top-left New Chat pill button without top branding clutter."""
    return st.button("＋ محادثة جديدة", key="new_chat_pill", type="secondary")


def render_history_sidebar(
    sessions: list[dict],
    active_session_id: str,
) -> tuple[bool, str | None, str | None]:
    """Render Gemini-style collapsible sidebar returning (new_chat_clicked, selected_sid, delete_sid)."""
    new_clicked = False
    selected_sid: str | None = None
    delete_sid: str | None = None

    with st.sidebar:
        st.markdown(
            '<div style="font-weight:700;font-size:1.02rem;color:#ffffff;margin-bottom:0.65rem;text-align:right;">'
            "سجل المحادثات"
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("＋ محادثة جديدة", key="sidebar_new_chat", type="primary", use_container_width=True):
            new_clicked = True

        st.markdown('<hr style="border-color:#2c2d30;margin:0.75rem 0;">', unsafe_allow_html=True)

        non_empty = [s for s in sessions if s.get("message_count", 0) > 0 or s["session_id"] == active_session_id]
        if not non_empty:
            st.markdown(
                '<div style="color:#9aa0a6;font-size:0.84rem;text-align:right;">لا توجد محادثات سابقة بعد.</div>',
                unsafe_allow_html=True,
            )
        else:
            for s in non_empty:
                sid = s["session_id"]
                is_active = sid == active_session_id
                label = s.get("title") or "محادثة جديدة"
                col_title, col_del = st.columns([5, 1])
                with col_title:
                    btn_type = "primary" if is_active else "secondary"
                    if st.button(f"💬 {label}", key=f"hist_open_{sid}", type=btn_type, use_container_width=True):
                        selected_sid = sid
                with col_del:
                    if st.button("✕", key=f"hist_del_{sid}", help="حذف المحادثة"):
                        delete_sid = sid

    return new_clicked, selected_sid, delete_sid


def render_empty_hero(identity: AppIdentity) -> None:
    """Render clean centered welcome heading with sparkle icon."""
    title_ar = html.escape(identity.app_name_ar)
    st.markdown(
        f"""
        <div class="gem-hero">
            <h1 class="gem-hero-title" style="display:inline-flex;align-items:center;justify-content:center;gap:12px;flex-wrap:wrap;">
                {_GEMINI_SPARKLE_SVG}
                <span>مرحبًا بك في {title_ar}</span>
            </h1>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_user_message(text: str) -> None:
    """Render sleek Gemini-style user message bubble with proper RTL/LTR alignment."""
    lang = detect_query_language(text)
    cls_dir = "is-rtl" if lang == "ar" else "is-ltr"
    safe_text = html.escape(text).replace("\n", "<br/>")
    st.markdown(
        f'<div class="gem-user-row {cls_dir}"><div class="gem-user-bubble">{safe_text}</div></div>',
        unsafe_allow_html=True,
    )


def _build_assistant_row_html(
    text: str,
    status: str = "answered",
    lang: Literal["ar", "en"] | None = None,
) -> str:
    """Build direction-isolated HTML for an assistant response row."""
    resolved_lang = lang or detect_query_language(text)
    cls_dir = "is-rtl" if resolved_lang == "ar" else "is-ltr"
    body_html = render_bidi_markdown_html(text, lang=resolved_lang)

    if status == "clarification_needed":
        body_html = f'<div class="gem-clarify-banner">{body_html}</div>'
    elif status == "error":
        body_html = f'<div class="gem-error-banner">{body_html}</div>'

    return (
        f'<div class="gem-assistant-row {cls_dir}">'
        f'<div class="gem-sparkle-avatar">{_GEMINI_SPARKLE_SVG}</div>'
        f'<div class="gem-assistant-body">{body_html}</div>'
        "</div>"
    )


def render_assistant_message(
    text: str,
    status: str = "answered",
    lang: Literal["ar", "en"] | None = None,
    videos: list[RecommendedVideo] | None = None,
) -> None:
    """Render clean Gemini assistant response (no citations, no thinking traces)."""
    st.markdown(_build_assistant_row_html(text, status=status, lang=lang), unsafe_allow_html=True)
    if videos:
        for vid in videos:
            st.markdown(build_video_card_html(vid), unsafe_allow_html=True)


def render_assistant_message_streaming(
    text: str,
    status: str = "answered",
    lang: Literal["ar", "en"] | None = None,
    videos: list[RecommendedVideo] | None = None,
) -> None:
    """Stream assistant response token-by-token smoothly with full RTL/Markdown rendering."""
    resolved_lang = lang or detect_query_language(text)
    tokens = re.findall(r"\S+\s*", text or "")
    slot = st.empty()

    if len(tokens) > 2:
        step = 2
        acc = ""
        for idx in range(0, len(tokens), step):
            acc += "".join(tokens[idx : idx + step])
            slot.markdown(
                _build_assistant_row_html(acc, status=status, lang=resolved_lang),
                unsafe_allow_html=True,
            )
            time.sleep(0.02)

    slot.markdown(
        _build_assistant_row_html(text, status=status, lang=resolved_lang),
        unsafe_allow_html=True,
    )
    if videos:
        for vid in videos:
            st.markdown(build_video_card_html(vid), unsafe_allow_html=True)


def render_bottom_right_logo(identity: AppIdentity) -> None:
    """Render small minimal logo at the bottom-right corner."""
    title_ar = html.escape(identity.app_name_ar)
    st.markdown(
        f"""
        <div class="gem-logo-bottom-right">
            {_GEMINI_SPARKLE_SVG}
            <span>{title_ar}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_bottom_left_social_dock(identity: AppIdentity) -> None:
    """Render subtle official LinkedIn, GitHub, and Telegram icons fixed on the bottom-left."""
    li = html.escape(identity.linkedin_url)
    gh = html.escape(identity.github_url)
    tg = html.escape(identity.telegram_url)
    tooltip = html.escape(identity.developer_attribution)
    st.markdown(
        f"""
        <div class="social-dock-left" title="{tooltip}">
            <a class="social-icon-btn" href="{li}" target="_blank" rel="noopener noreferrer" title="LinkedIn — Mostafa Hammad" aria-label="LinkedIn">
                {_LINKEDIN_SVG}
            </a>
            <a class="social-icon-btn" href="{gh}" target="_blank" rel="noopener noreferrer" title="GitHub — Open Source Code" aria-label="GitHub">
                {_GITHUB_SVG}
            </a>
            <a class="social-icon-btn" href="{tg}" target="_blank" rel="noopener noreferrer" title="Telegram Channel" aria-label="Telegram">
                {_TELEGRAM_SVG}
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )
