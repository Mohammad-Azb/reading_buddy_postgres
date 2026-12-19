"""An index of each user's past conversations.

LangGraph's checkpointer stores conversations by thread_id, but it has no
notion of "which user owns this thread". So we keep our own small index in
the same PostgresStore:

    namespace (user_id, "threads") -> key = thread_id
    value = {"title", "created_at", "last_active"}

The messages themselves still live in the checkpoint tables; this index only
makes them findable so a user can reopen an old chat and keep talking.
"""
from datetime import datetime, timezone

from database import get_postgres_resources

store = get_postgres_resources().store

THREADS = "threads"


def _ns(user_id: str) -> tuple[str, str]:
    return (user_id, THREADS)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def upsert_thread(user_id: str, thread_id: str, first_message: str) -> None:
    """Register a thread on its first message; afterwards just bump last_active."""
    now = _now()
    existing = store.get(_ns(user_id), thread_id)
    if existing:
        value = {**existing.value, "last_active": now}
    else:
        text = " ".join(first_message.split())
        title = (text[:57] + "…") if len(text) > 58 else (text or "New chat")
        value = {"title": title, "created_at": now, "last_active": now}
    store.put(_ns(user_id), thread_id, value)


def list_threads(user_id: str) -> list[dict]:
    """This user's conversations, most recently active first."""
    items = store.search(_ns(user_id), limit=200)
    threads = [{"thread_id": item.key, **item.value} for item in items]
    return sorted(threads, key=lambda t: t.get("last_active", ""), reverse=True)
