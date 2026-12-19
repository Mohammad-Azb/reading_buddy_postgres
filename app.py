"""Streamlit interface for the LangGraph Reading Buddy.

Run with: streamlit run app.py

- Type your name in the sidebar: your reading profile (long-term memory) and
  your past chats are looked up by that name.
- Click an old chat in the sidebar to reopen it and keep talking. Its messages
  and any pending approval are restored from PostgreSQL checkpoints.
- The 🗄️ Database tab shows the PostgreSQL tables as they change.

The user_id and thread_id are kept in the URL, so a browser refresh returns to
the same reader and conversation.
"""
import uuid
from datetime import datetime, timezone

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from database import get_postgres_resources
from db_viewer import render_database_tab
from graph import graph
from memory import KINDS, get_memories
from threads import list_threads, upsert_thread
from util import extract_text, normalize_user_id

st.set_page_config(page_title="Reading Buddy", page_icon="📚", layout="wide")
st.title("📚 Reading Buddy")
st.caption(
    "A LangGraph demo: messages · custom reducers · PostgreSQL memory · "
    "human-in-the-loop · tools"
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def wide_button(label: str, **kwargs) -> bool:
    """A full-width button that works on old and new Streamlit versions."""
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def ago(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        seconds = (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds()
    except ValueError:
        return ""
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} d ago"


def open_thread(thread_id: str) -> None:
    st.session_state.thread_id = thread_id
    st.query_params["thread_id"] = thread_id


def new_thread() -> None:
    """Start a fresh conversation (it appears in the list after its first message)."""
    open_thread(str(uuid.uuid4()))
    st.query_params["user_id"] = st.session_state.user_id


# --------------------------------------------------------------------------- #
# Identity (restored from the URL after a refresh)
# --------------------------------------------------------------------------- #
if "user_id" not in st.session_state:
    st.session_state.user_id = normalize_user_id(st.query_params.get("user_id", "alice"))
if "thread_id" not in st.session_state:
    st.session_state.thread_id = st.query_params.get("thread_id") or str(uuid.uuid4())
    st.query_params["thread_id"] = st.session_state.thread_id

with st.sidebar:
    st.header("👤 Reader")
    typed = st.text_input("Your name", value=st.session_state.user_id)
    typed_id = normalize_user_id(typed)
    if not typed_id:
        st.warning("Enter a name to load your reading profile and chats.")
        st.stop()
    if typed_id != st.session_state.user_id:
        st.session_state.user_id = typed_id
        new_thread()
    st.caption("Names aren't case-sensitive: “Alice” and “alice” are the same reader.")

st.query_params["user_id"] = st.session_state.user_id
user_id = st.session_state.user_id
threads = list_threads(user_id)

with st.sidebar:
    st.divider()
    st.subheader("🗂️ Your chats")
    if wide_button("➕ New chat"):
        new_thread()
        st.rerun()

    if not threads:
        st.caption("_No saved chats yet — say hello!_")
    for t in threads[:20]:
        is_current = t["thread_id"] == st.session_state.thread_id
        label = f"{'▶ ' if is_current else ''}{t['title']}  ·  {ago(t.get('last_active'))}"
        if wide_button(label, key=f"open_{t['thread_id']}", disabled=is_current):
            open_thread(t["thread_id"])
            st.rerun()
    if len(threads) > 20:
        st.caption(f"Showing your 20 most recent of {len(threads)} chats.")

    st.divider()
    st.subheader("🧠 Reading profile")
    st.caption(f"What I remember about **{user_id}**, across all chats:")
    memories = get_memories(user_id)
    if memories:
        for kind, label in KINDS.items():
            items = [m["item"] for m in memories if m["kind"] == kind]
            if items:
                st.markdown(f"**{label}**")
                for item in items:
                    st.write(f"- {item}")
    else:
        st.caption("_Nothing saved yet — tell me about a book you loved!_")

# --------------------------------------------------------------------------- #
# Load the current conversation from PostgreSQL
# --------------------------------------------------------------------------- #
config = {"configurable": {"thread_id": st.session_state.thread_id}}
# Used only when running the graph: stops a runaway search/scrape loop early.
run_config = {**config, "recursion_limit": 15}
snapshot = graph.get_state(config)
current_values = snapshot.values or {}
pending_interrupts = snapshot.interrupts

tab_chat, tab_db = st.tabs(["💬 Chat", "🗄️ Database"])

with tab_chat:
    messages = current_values.get("messages", [])
    if not messages:
        st.info(
            "Ask for recommendations (“Something like *The Name of the Wind*?”), or tell me "
            "about your reading — “I just finished Dune” — and I'll offer to remember it."
        )

    # Render from the persisted graph state, not Streamlit's session_state, so
    # old chats and refreshes show exactly what's stored in PostgreSQL.
    for message in messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(extract_text(message.content))
        elif isinstance(message, AIMessage) and not message.tool_calls:
            reply = extract_text(message.content).strip()
            if reply:
                with st.chat_message("assistant"):
                    st.markdown(reply)

    # The custom reducer's compact, de-duplicated history of tool outputs.
    search_results = current_values.get("search_results", [])
    if search_results:
        with st.expander(
            f"🔎 Tool results tracked by the custom reducer ({len(search_results)} unique entries)"
        ):
            for record in reversed(search_results):
                tool_name, _, content = record.partition("\n")
                st.markdown(f"**{tool_name}**")
                st.write(content)

    # A pending approval is read from the checkpoint, so it survives refreshes
    # and reopening an old chat.
    approve = reject = False
    if pending_interrupts:
        payload = pending_interrupts[0].value
        with st.chat_message("assistant"):
            st.warning(f"🤔 **Approval needed:** {payload['message']}")
            col1, col2 = st.columns(2)
            approve = col1.button("✅ Approve & remember", key="approve")
            reject = col2.button("❌ Reject", key="reject")

# The chat box stays pinned to the bottom of the page (hidden while waiting
# for an approval, because the graph is paused until you decide).
user_input = None
if not pending_interrupts:
    user_input = st.chat_input("Ask about books, or tell me what you've read or want to read…")

with tab_db:
    render_database_tab(
        postgres=get_postgres_resources(),
        graph=graph,
        config=config,
        user_id=user_id,
        thread_id=st.session_state.thread_id,
        thread_ids=[t["thread_id"] for t in threads],
    )

# --------------------------------------------------------------------------- #
# Run the graph (after the tabs render; st.rerun() then redraws everything,
# including the Database tab, with the newly written rows)
# --------------------------------------------------------------------------- #
if approve or reject:
    with st.spinner("Saving your decision…"):
        graph.invoke(Command(resume={"approved": approve}), config=run_config)
    upsert_thread(user_id, st.session_state.thread_id, "")
    st.rerun()

if user_input:
    try:
        with st.spinner("Thinking…"):
            graph.invoke(
                {
                    "messages": [("user", user_input)],
                    "user_id": user_id,
                    "search_results": [],
                },
                config=run_config,
            )
    except Exception as exc:
        st.error(f"Something went wrong while talking to the model: {exc}")
    else:
        upsert_thread(user_id, st.session_state.thread_id, user_input)
        st.rerun()
