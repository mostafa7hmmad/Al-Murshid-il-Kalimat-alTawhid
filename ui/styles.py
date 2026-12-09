"""Google Gemini-inspired dark UI styling with surgical Arabic RTL & bidirectional CSS."""

from __future__ import annotations

import streamlit as st


GEMINI_UI_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&family=Amiri:wght@400;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --gem-bg: #131314;
    --gem-surface: #1e1f20;
    --gem-user-bubble: #282a2c;
    --gem-border: #333537;
    --gem-text: #e3e3e3;
    --gem-muted: #9aa0a6;
    --gem-accent: #a8c7fa;
    --gem-quran: #d2e3fc;
}

/* Keep outer Streamlit shell LTR so layout, flexboxes, and fixed bottom-left dock never invert */
html, body, .stApp {
    background-color: var(--gem-bg) !important;
    color: var(--gem-text) !important;
    font-family: 'Cairo', 'Inter', 'Segoe UI', 'Tahoma', sans-serif !important;
}

/* Hide only Deploy & MainMenu chrome while keeping the sidebar toggle icon visible on all viewports */
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
#MainMenu,
footer {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    pointer-events: none !important;
    z-index: 1200 !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
    position: fixed !important;
    top: 14px !important;
    left: 14px !important;
    z-index: 1201 !important;
    width: 36px !important;
    height: 36px !important;
    border-radius: 50% !important;
    background-color: var(--gem-surface) !important;
    border: 1px solid var(--gem-border) !important;
    color: var(--gem-text) !important;
    align-items: center !important;
    justify-content: center !important;
}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg {
    color: var(--gem-text) !important;
    fill: currentColor !important;
    opacity: 1 !important;
    visibility: visible !important;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] * {
    pointer-events: auto !important;
    color: var(--gem-text) !important;
}

/* Gemini Dark Collapsible Chat History Sidebar */
section[data-testid="stSidebar"] {
    background-color: #18191b !important;
    border-right: 1px solid var(--gem-border) !important;
    direction: rtl;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1rem !important;
}
section[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    text-align: right !important;
    justify-content: flex-start !important;
    background: transparent !important;
    color: var(--gem-text) !important;
    border: 1px solid transparent !important;
    border-radius: 12px !important;
    padding: 0.45rem 0.7rem !important;
    font-size: 0.87rem !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
section[data-testid="stSidebar"] div.stButton > button:hover {
    background: rgba(255, 255, 255, 0.06) !important;
    border-color: rgba(168, 199, 250, 0.25) !important;
}
section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background: rgba(168, 199, 250, 0.14) !important;
    border: 1px solid rgba(168, 199, 250, 0.35) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* Centered Gemini conversation column */
[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 820px !important;
    padding-top: 1.25rem !important;
    padding-bottom: 6.5rem !important;
    margin: 0 auto !important;
}

/* Top-Left Floating New Chat Pill Button (visible when sidebar is collapsed) */
.st-key-new_chat_pill {
    position: fixed !important;
    top: 16px !important;
    left: 60px !important;
    z-index: 100 !important;
    width: auto !important;
}
.st-key-new_chat_pill > button[kind="secondary"] {
    background-color: var(--gem-surface) !important;
    color: var(--gem-text) !important;
    border: 1px solid var(--gem-border) !important;
    border-radius: 999px !important;
    padding: 0.38rem 1.0rem !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    transition: background-color 0.18s ease, border-color 0.18s ease;
    white-space: nowrap !important;
}
.st-key-new_chat_pill > button[kind="secondary"]:hover {
    background-color: #2b2d30 !important;
    border-color: var(--gem-accent) !important;
    color: #ffffff !important;
}

/* Gemini Empty-State Greeting Centered Horizontally & Vertically */
.gem-hero {
    min-height: 58vh;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    margin: 0 auto;
    padding: 0 1rem;
    direction: rtl;
}
.gem-hero-title {
    font-size: 2.35rem;
    font-weight: 700;
    line-height: 1.4;
    margin: 0;
    background: linear-gradient(90deg, #4285f4 0%, #9b72cb 50%, #d96570 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* User Message Bubble (Right-aligned for Arabic, Left-aligned for English) */
.gem-user-row {
    display: flex;
    width: 100%;
    margin: 1.1rem 0 0.9rem 0;
}
.gem-user-row.is-rtl {
    justify-content: flex-end;
}
.gem-user-row.is-ltr {
    justify-content: flex-start;
}
.gem-user-bubble {
    background-color: var(--gem-user-bubble);
    color: var(--gem-text);
    padding: 0.78rem 1.2rem;
    max-width: 80%;
    font-size: 1.01rem;
    line-height: 1.75;
    border: 1px solid rgba(255, 255, 255, 0.05);
    word-wrap: break-word;
}
.gem-user-row.is-rtl .gem-user-bubble {
    border-radius: 20px 20px 6px 20px;
    direction: rtl;
    text-align: right;
    unicode-bidi: isolate;
}
.gem-user-row.is-ltr .gem-user-bubble {
    border-radius: 20px 20px 20px 6px;
    direction: ltr;
    text-align: left;
    unicode-bidi: isolate;
}

/* Assistant Response Row (Clean Gemini borderless style + sparkle icon) */
.gem-assistant-row {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    width: 100%;
    margin: 0.6rem 0 1.6rem 0;
}
.gem-assistant-row.is-rtl {
    flex-direction: row-reverse;
}
.gem-assistant-row.is-ltr {
    flex-direction: row;
}
.gem-sparkle-avatar {
    flex-shrink: 0;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: rgba(168, 199, 250, 0.10);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
}
.gem-assistant-body {
    flex: 1;
    min-width: 0;
}

/* Surgical Arabic RTL & English LTR Prose Formatting */
.gem-prose {
    color: var(--gem-text);
    font-size: 1.04rem;
    line-height: 1.9;
    word-wrap: break-word;
}
.gem-prose[dir="rtl"] {
    direction: rtl;
    text-align: right;
    unicode-bidi: isolate;
    font-family: 'Cairo', 'Segoe UI', 'Tahoma', sans-serif;
}
.gem-prose[dir="ltr"] {
    direction: ltr;
    text-align: left;
    unicode-bidi: isolate;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.gem-prose[dir="rtl"] p,
.gem-prose[dir="rtl"] h1,
.gem-prose[dir="rtl"] h2,
.gem-prose[dir="rtl"] h3,
.gem-prose[dir="rtl"] h4,
.gem-prose[dir="rtl"] blockquote {
    direction: rtl;
    text-align: right;
    unicode-bidi: isolate;
    margin: 0 0 0.75rem 0;
}
.gem-prose[dir="rtl"] h1,
.gem-prose[dir="rtl"] h2,
.gem-prose[dir="rtl"] h3 {
    color: #ffffff;
    font-weight: 700;
    margin-top: 0.9rem;
}
.gem-prose[dir="rtl"] ol,
.gem-prose[dir="rtl"] ul {
    direction: rtl;
    text-align: right;
    unicode-bidi: isolate;
    padding-right: 1.65rem !important;
    padding-left: 0 !important;
    margin: 0.45rem 0 0.85rem 0;
    list-style-position: outside;
}
.gem-prose[dir="rtl"] li {
    direction: rtl;
    text-align: right;
    unicode-bidi: isolate;
    margin-bottom: 0.45rem;
}
.gem-prose[dir="ltr"] ol,
.gem-prose[dir="ltr"] ul {
    direction: ltr;
    text-align: left;
    padding-left: 1.5rem !important;
    padding-right: 0 !important;
    margin: 0.45rem 0 0.85rem 0;
}
.gem-prose[dir="ltr"] li {
    margin-bottom: 0.4rem;
}
.gem-prose strong {
    color: #ffffff;
    font-weight: 700;
}

/* Quranic verse isolation & scholarly typography */
.gem-quran {
    font-family: 'Amiri', 'Traditional Arabic', 'Cairo', serif;
    font-size: 1.15rem;
    color: var(--gem-quran);
    unicode-bidi: isolate;
}

/* Clarification & subtle out-of-domain styling */
.gem-clarify-banner {
    background: rgba(168, 199, 250, 0.08);
    border: 1px solid rgba(168, 199, 250, 0.28);
    border-radius: 14px;
    padding: 0.9rem 1.15rem;
}
.gem-error-banner {
    background: rgba(242, 139, 130, 0.10);
    border: 1px solid rgba(242, 139, 130, 0.35);
    border-radius: 14px;
    padding: 0.85rem 1.15rem;
    color: #f6aea9;
}

/* Transient Thinking/Loading Pulse (Removed immediately once answer arrives) */
.gem-loading-row {
    display: flex;
    align-items: center;
    gap: 10px;
    direction: rtl;
    color: var(--gem-muted);
    font-size: 0.92rem;
    padding: 0.5rem 0;
}
@keyframes gemPulse {
    0%, 100% { opacity: 0.35; transform: scale(0.92); }
    50% { opacity: 1.0; transform: scale(1.08); }
}
.gem-pulse-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: linear-gradient(135deg, #4285f4, #d96570);
    animation: gemPulse 1.2s ease-in-out infinite;
}

/* Clickable YouTube Video Preview Card */
a.gem-yt-card {
    display: block;
    max-width: 460px;
    margin: 0.95rem 0 0.4rem auto;
    background: var(--gem-surface);
    border: 1px solid var(--gem-border);
    border-radius: 16px;
    overflow: hidden;
    text-decoration: none !important;
    color: var(--gem-text) !important;
    direction: rtl;
    text-align: right;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}
a.gem-yt-card:hover {
    transform: translateY(-2px);
    border-color: rgba(168, 199, 250, 0.45);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.42);
}
.gem-yt-thumb-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #0b0b0c;
    overflow: hidden;
}
.gem-yt-thumb {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.25s ease, filter 0.25s ease;
}
a.gem-yt-card:hover .gem-yt-thumb {
    transform: scale(1.03);
    filter: brightness(0.92);
}
.gem-yt-play {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    opacity: 0.92;
    filter: drop-shadow(0 4px 12px rgba(0, 0, 0, 0.55));
    transition: transform 0.18s ease, opacity 0.18s ease;
}
a.gem-yt-card:hover .gem-yt-play {
    transform: translate(-50%, -50%) scale(1.08);
    opacity: 1;
}
.gem-yt-duration {
    position: absolute;
    bottom: 10px;
    left: 10px;
    background: rgba(0, 0, 0, 0.84);
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 6px;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.gem-yt-body {
    padding: 0.9rem 1.05rem 1rem 1.05rem;
}
.gem-yt-title {
    font-weight: 700;
    font-size: 0.98rem;
    color: #ffffff;
    line-height: 1.5;
}
.gem-yt-meta {
    font-size: 0.85rem;
    color: var(--gem-muted);
    margin-top: 0.3rem;
}
.gem-yt-scope {
    margin-top: 0.45rem;
    font-size: 0.82rem;
    color: #9aa0a6;
    line-height: 1.55;
    padding-top: 0.45rem;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
}
.gem-yt-cta {
    display: inline-block;
    margin-top: 0.65rem;
    padding: 0.34rem 0.9rem;
    background: rgba(255, 0, 0, 0.14);
    color: #ff8a80;
    border: 1px solid rgba(255, 82, 82, 0.35);
    border-radius: 999px;
    font-size: 0.83rem;
    font-weight: 600;
}
a.gem-yt-card:hover .gem-yt-cta {
    background: rgba(255, 0, 0, 0.24);
    color: #ffffff;
}

/* Gemini Pill Chat Input Bar */
[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(180deg, rgba(19,19,20,0) 0%, #131314 28%) !important;
    padding-top: 1rem !important;
    padding-bottom: 1.2rem !important;
}
[data-testid="stChatInput"] {
    max-width: 820px !important;
    margin: 0 auto !important;
    background-color: var(--gem-surface) !important;
    border: 1px solid var(--gem-border) !important;
    border-radius: 28px !important;
    padding: 0.25rem 0.5rem !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35) !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--gem-accent) !important;
}
[data-testid="stChatInput"] textarea {
    color: var(--gem-text) !important;
    unicode-bidi: plaintext !important;
    text-align: start !important;
    font-family: 'Cairo', 'Inter', sans-serif !important;
    font-size: 0.98rem !important;
}

/* Subtle Bottom-Right Minimal Logo */
.gem-logo-bottom-right {
    position: fixed;
    right: 22px;
    bottom: 22px;
    z-index: 999;
    display: flex;
    align-items: center;
    gap: 8px;
    direction: rtl;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(30, 31, 32, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(8px);
    color: var(--gem-text);
    font-size: 0.84rem;
    font-weight: 600;
    pointer-events: none;
}

/* Subtle Top-Right Official Social Links (LinkedIn, GitHub, Telegram) */
.social-dock-left {
    position: fixed;
    top: 20px;
    right: 20px;
    z-index: 999;
    display: flex;
    flex-direction: row;
    gap: 10px;
}
.social-icon-btn {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: rgba(30, 31, 32, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.09);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #9aa0a6;
    text-decoration: none !important;
    transition: all 0.18s ease;
    backdrop-filter: blur(8px);
}
.social-icon-btn:hover {
    color: var(--gem-accent);
    border-color: rgba(168, 199, 250, 0.45);
    background: #282a2c;
    transform: translateY(-1px);
}

@media (max-width: 960px) {
    .block-container {
        padding-top: 3.4rem !important;
        padding-bottom: 145px !important;
    }
    .st-key-new_chat_pill {
        top: 14px !important;
        left: 58px !important;
    }
    .st-key-new_chat_pill > button[kind="secondary"] {
        padding: 0.30rem 0.72rem !important;
        font-size: 0.79rem !important;
    }
    .social-dock-left {
        top: 14px;
        right: 12px;
        left: auto;
        bottom: auto;
        flex-direction: row;
        gap: 8px;
    }
    .social-icon-btn {
        width: 34px;
        height: 34px;
    }
    .gem-logo-bottom-right {
        right: 12px;
        bottom: 98px;
        font-size: 0.76rem;
        padding: 5px 10px;
    }
    .gem-hero-title {
        font-size: 1.85rem;
    }
    .gem-user-bubble {
        max-width: 92%;
    }
}
</style>
"""


def inject_gemini_styles() -> None:
    """Inject Gemini-inspired dark theme and surgical RTL/Bidi CSS."""
    st.markdown(GEMINI_UI_CSS, unsafe_allow_html=True)
