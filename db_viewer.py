"""A read-only, educational viewer for the tables LangGraph creates in PostgreSQL.

Nothing here writes to the database. It runs plain SELECTs through the same
connection pool the graph uses, so you can watch rows appear as you chat.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from util import extract_text

ROW_LIMIT = 200

TABLES = {
    "store": {
        "title": "store — long-term memory",
        "open": True,
        "order": "updated_at DESC",
        "blurb": (
            "Written by **PostgresStore**. One row = one remembered fact. `prefix` is the "
            "namespace (`user.reading_profile` holds your reading profile, `user.threads` "
            "is the index of your chats) and `key` identifies the fact inside it. It isn't "
            "tied to any conversation, so it survives new chats and restarts. "
            "Try: say you loved a book, approve it, and watch a row appear here."
        ),
    },
    "checkpoints": {
        "title": "checkpoints — short-term memory (one row per graph step)",
        "open": True,
        "order": "checkpoint_id DESC",
        "blurb": (
            "Written by **PostgresSaver** after every step of the graph (your message, the "
            "model's reply, each tool run…). `thread_id` is the conversation, "
            "`checkpoint_id` the step, and `parent_checkpoint_id` links to the step before "
            "it, which is how history and “time travel” work. `metadata` records which "
            "step and source produced it."
        ),
    },
    "checkpoint_blobs": {
        "title": "checkpoint_blobs — the actual state values",
        "open": False,
        "order": "thread_id, channel, version DESC",
        "blurb": (
            "The big values of each state **channel** (`messages`, `search_results`, "
            "`user_id`…) are stored here, serialized as msgpack bytes, and only re-saved "
            "when they change. The `blob` column below is decoded where possible, "
            "otherwise you'll see its size."
        ),
    },
    "checkpoint_writes": {
        "title": "checkpoint_writes — pending writes per task",
        "open": False,
        "order": "checkpoint_id DESC, task_id, idx",
        "blurb": (
            "Updates a node has produced during a step, saved *before* the step is "
            "committed. This is what lets LangGraph resume after a crash or an "
            "`interrupt()`: the approval question you answer lives here while the graph is "
            "paused."
        ),
    },
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _show_df(df: pd.DataFrame) -> None:
    """st.dataframe at full width, across Streamlit versions."""
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def _short(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _pretty(obj) -> str:
    """Compact one-line rendering of decoded state values (messages etc.)."""
    if isinstance(obj, (list, tuple)):
        body = "; ".join(_pretty(o) for o in obj[:6])
        return f"[{body}{' …' if len(obj) > 6 else ''}]"
    if hasattr(obj, "type") and hasattr(obj, "content"):
        calls = getattr(obj, "tool_calls", None)
        if calls:
            return f"{obj.type} → calls {', '.join(c['name'] for c in calls)}"
        return f"{obj.type}: {_short(extract_text(obj.content), 80)!r}"
    return repr(obj)


def _describe_blob(serde, kind, raw: bytes) -> str:
    if kind == "empty" or not raw:
        return "∅ (empty)"
    try:
        return _short(_pretty(serde.loads_typed((kind, raw))))
    except Exception:
        return f"<{kind or 'binary'} · {len(raw)} bytes>"


def _row_id(table: str, r: dict) -> tuple:
    """What makes a row 'the same row' between refreshes."""
    if table == "store":
        return (r.get("prefix"), r.get("key"), str(r.get("updated_at")))
    if table == "checkpoints":
        return (r.get("thread_id"), r.get("checkpoint_id"))
    if table == "checkpoint_blobs":
        return (r.get("thread_id"), r.get("channel"), r.get("version"))
    return (r.get("thread_id"), r.get("checkpoint_id"), r.get("task_id"), r.get("idx"))


def _where(table: str, scope: str, user_id: str, thread_id: str, thread_ids: list[str]):
    """SQL WHERE clause + params for the chosen scope."""
    if scope == "Everything":
        return "", ()
    if table == "store":
        prefixes = [f"{user_id}.reading_profile", f"{user_id}.threads"]
        return "WHERE prefix = ANY(%s)", (prefixes,)
    if scope == "This conversation":
        return "WHERE thread_id = %s", (thread_id,)
    return "WHERE thread_id = ANY(%s)", (thread_ids,)


def _fetch(pool, sql: str, params: tuple = ()) -> list[dict]:
    with pool.connection() as conn:
        return conn.execute(sql, params).fetchall()


def _track_changes(key: str, ids: set) -> set:
    """Remember which rows are new since this view last changed.

    The first time a view is shown nothing is flagged. After that, whenever the
    set of rows changes, the rows that weren't there before are flagged 🆕 and
    stay flagged until the next change.
    """
    seen = st.session_state.setdefault("db_seen", {})
    flagged = st.session_state.setdefault("db_flagged", {})
    if key not in seen:
        seen[key], flagged[key] = ids, set()
    elif ids != seen[key]:
        flagged[key] = ids - seen[key]
        seen[key] = ids
    return flagged[key]


def _to_frame(table: str, rows: list[dict], flagged: set, serde) -> pd.DataFrame:
    records = []
    for r in rows:
        rec = {"new": "🆕" if _row_id(table, r) in flagged else ""}
        for col, value in r.items():
            if isinstance(value, (bytes, bytearray, memoryview)):
                rec[col] = _describe_blob(serde, r.get("type"), bytes(value))
            elif isinstance(value, (dict, list)):
                rec[col] = _short(json.dumps(value, default=str))
            else:
                rec[col] = value
        records.append(rec)
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- #
# The decoded, human-friendly view of one conversation's checkpoints
# --------------------------------------------------------------------------- #
def _render_history(graph, config) -> None:
    try:
        snapshots = list(graph.get_state_history(config))[:100]
    except Exception as exc:  # pragma: no cover - display only
        st.warning(f"Couldn't read this thread's history: {exc}")
        return
    if not snapshots:
        st.caption("No checkpoints for this conversation yet — send a message first.")
        return

    rows = []
    for snap in reversed(snapshots):  # oldest first
        values = snap.values or {}
        messages = values.get("messages", [])
        meta = snap.metadata or {}
        rows.append(
            {
                "step": meta.get("step"),
                "source": meta.get("source"),
                "next node": ", ".join(snap.next) if snap.next else "— finished",
                "messages": len(messages),
                "tool results": len(values.get("search_results", [])),
                "last message": _short(_pretty(messages[-1]), 110) if messages else "",
                "status": "⏸ waiting for approval" if snap.interrupts else "",
                "saved at": snap.created_at,
                "checkpoint": str(snap.config["configurable"]["checkpoint_id"])[:8],
            }
        )
    _show_df(pd.DataFrame(rows))


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def render_database_tab(postgres, graph, config, user_id, thread_id, thread_ids) -> None:
    st.markdown(
        "This is the PostgreSQL database behind the chat, read live. Send a message in the "
        "**Chat** tab, come back here, and the rows that were just written are marked 🆕."
    )

    top = st.columns([3, 1])
    scope = top[0].radio(
        "Show rows for",
        ["This conversation", "This user", "Everything"],
        horizontal=True,
        key="db_scope",
        help=(
            "Checkpoint tables are filtered by thread_id; the store table is filtered by "
            "the user's namespace. 'Everything' shows every user and every chat."
        ),
    )
    top[1].button("🔄 Refresh")  # any interaction re-runs the script and re-queries

    pool, serde = postgres.pool, postgres.checkpointer.serde
    data: dict[str, tuple[list[dict], int, set]] = {}
    for table, info in TABLES.items():
        where, params = _where(table, scope, user_id, thread_id, thread_ids)
        try:
            rows = _fetch(
                postgres.pool,
                f"SELECT * FROM {table} {where} ORDER BY {info['order']} LIMIT {ROW_LIMIT}",
                params,
            )
            total = _fetch(pool, f"SELECT count(*) AS n FROM {table} {where}", params)[0]["n"]
        except Exception as exc:
            st.error(f"Couldn't read `{table}`: {exc}")
            return
        key = f"{table}|{scope}|{user_id}|{thread_id}"
        flagged = _track_changes(key, {_row_id(table, r) for r in rows})
        data[table] = (rows, total, flagged)

    metric_cols = st.columns(len(TABLES))
    for col, (table, (_, total, flagged)) in zip(metric_cols, data.items()):
        col.metric(table, total, delta=f"+{len(flagged)} new" if flagged else None)

    for table, info in TABLES.items():
        rows, total, flagged = data[table]
        with st.expander(f"{info['title']}  ·  {total} row(s)", expanded=info["open"]):
            st.markdown(info["blurb"])
            where, _ = _where(table, scope, user_id, thread_id, thread_ids)
            st.code(
                f"SELECT * FROM {table} {where.replace('%s', '…')} "
                f"ORDER BY {info['order']} LIMIT {ROW_LIMIT};",
                language="sql",
            )
            if rows:
                _show_df(_to_frame(table, rows, flagged, serde))
                if total > ROW_LIMIT:
                    st.caption(f"Showing the newest {ROW_LIMIT} of {total} rows.")
            else:
                st.caption("No rows yet.")

    st.subheader("🕰️ This conversation, step by step")
    st.caption(
        "The same checkpoints, decoded by LangGraph (`graph.get_state_history`). Each row is "
        "a snapshot of the whole state after one step. Reading top to bottom is the "
        "conversation as the graph lived it: input → agent → tools → agent…"
    )
    _render_history(graph, config)
