"""Clean Gemini-inspired Streamlit entry point for المرشد إلى كلمة التوحيد."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.container import AppContainer
from src.app.orchestrator import ChatOrchestrator
from src.config.settings import load_app_identity
from src.schemas.models import ChatResponse
from ui.components import (
    render_assistant_message,
    render_assistant_message_streaming,
    render_bottom_left_social_dock,
    render_empty_hero,
    render_history_sidebar,
    render_top_bar,
    render_user_message,
)
from ui.styles import inject_gemini_styles


@st.cache_resource(show_spinner=False)
def get_orchestrator(_cache_version: str = "v7_persistent_history") -> ChatOrchestrator:
    """Initialize backend container once per server process with GPU warmup."""
    container = AppContainer.build(require_llms=False)
    return ChatOrchestrator(container)


def _resolve_persistent_user_id() -> str:
    """Keep a persistent per-user ID via URL query params so history survives browser reloads."""
    uid = st.query_params.get("uid")
    if isinstance(uid, list):
        uid = uid[0] if uid else ""
    uid = (uid or "").strip()
    if not uid:
        uid = st.session_state.get("user_id") or uuid.uuid4().hex[:12]
        st.query_params["uid"] = uid
    st.session_state["user_id"] = uid
    return uid


def main() -> None:
    identity = load_app_identity()
    st.set_page_config(
        page_title=f"{identity.app_name_ar} | {identity.app_name_en}",
        page_icon="✨",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    inject_gemini_styles()

    orchestrator = get_orchestrator()
    user_id = _resolve_persistent_user_id()

    if "session_id" not in st.session_state:
        url_sid = st.query_params.get("sid")
        if isinstance(url_sid, list):
            url_sid = url_sid[0] if url_sid else ""
        url_sid = (url_sid or "").strip()
        if url_sid:
            sess = orchestrator.get_or_create_session(url_sid, user_id=user_id)
            st.session_state["session_id"] = sess.session_id
            st.session_state["ui_messages"] = orchestrator.load_user_session(user_id, sess.session_id)
        else:
            sess = orchestrator.get_or_create_session(user_id=user_id)
            st.session_state["session_id"] = sess.session_id
            st.query_params["sid"] = sess.session_id
            st.session_state["ui_messages"] = []
    if "ui_messages" not in st.session_state:
        st.session_state["ui_messages"] = []

    saved_sessions = orchestrator.list_user_sessions(user_id)
    sidebar_new, select_sid, delete_sid = render_history_sidebar(
        sessions=saved_sessions,
        active_session_id=st.session_state["session_id"],
    )

    if delete_sid:
        orchestrator.delete_user_session(user_id, delete_sid)
        if delete_sid == st.session_state["session_id"]:
            new_sess = orchestrator.reset_session(delete_sid, user_id=user_id)
            st.session_state["session_id"] = new_sess.session_id
            st.query_params["sid"] = new_sess.session_id
            st.session_state["ui_messages"] = []
        st.rerun()

    if select_sid and select_sid != st.session_state["session_id"]:
        st.session_state["session_id"] = select_sid
        st.query_params["sid"] = select_sid
        st.session_state["ui_messages"] = orchestrator.load_user_session(user_id, select_sid)
        st.rerun()

    if render_top_bar(identity) or sidebar_new:
        new_sess = orchestrator.reset_session(st.session_state["session_id"], user_id=user_id)
        st.session_state["session_id"] = new_sess.session_id
        st.query_params["sid"] = new_sess.session_id
        st.session_state["ui_messages"] = []
        st.rerun()

    if not st.session_state["ui_messages"]:
        render_empty_hero(identity)

    for msg in st.session_state["ui_messages"]:
        if msg["role"] == "user":
            render_user_message(msg["message_ar"])
        else:
            render_assistant_message(
                text=msg["message_ar"],
                status=msg.get("status", "answered"),
                lang=msg.get("response_language", "ar"),
                videos=msg.get("recommended_resources"),
            )

    user_query = st.chat_input("اسأل عن العقيدة الإسلامية والتوحيد...")

    if user_query:
        clean_q = user_query.strip()
        if clean_q:
            st.session_state["ui_messages"].append({"role": "user", "message_ar": clean_q})
            render_user_message(clean_q)

            # Transient loading indicator cleared immediately before rendering final answer
            loading_slot = st.empty()
            loading_slot.markdown(
                '<div class="gem-loading-row"><div class="gem-pulse-dot"></div><span>جارٍ إعداد الإجابة...</span></div>',
                unsafe_allow_html=True,
            )

            response: ChatResponse = orchestrator.handle_turn(
                st.session_state["session_id"],
                clean_q,
                user_id=user_id,
            )
            loading_slot.empty()

            assistant_record = {
                "role": "assistant",
                "status": response.status,
                "response_language": response.response_language,
                "message_ar": response.message_ar,
                "recommended_resources": response.recommended_resources,
            }
            render_assistant_message_streaming(
                text=response.message_ar,
                status=response.status,
                lang=response.response_language,
                videos=response.recommended_resources,
            )
            st.session_state["ui_messages"].append(assistant_record)
            st.rerun()

    render_bottom_left_social_dock(identity)


if __name__ == "__main__":
    main()
