"""Long-term memory: a reader's profile, stored in LangGraph's PostgreSQL store.

Namespace per user : (user_id, "reading_profile")
Key                : "<kind>:<item, lower-cased>"
Value              : {"kind": ..., "item": ...}

Unlike the graph checkpointer (one conversation = one thread_id), this store
is shared by ALL of a user's conversations and survives app restarts.
"""
from database import get_postgres_resources

store = get_postgres_resources().store

PROFILE = "reading_profile"

# kind -> label shown in the UI (the order here is the display order)
KINDS = {
    "likes": "❤️ Likes",
    "dislikes": "🚫 Dislikes",
    "has_read": "✅ Has read",
    "want_to_read": "📌 Want to read",
    "goal": "🎯 Reading goal",
}

# Saving the key on the left makes the key on the right obsolete,
# e.g. finishing a book removes it from the "want to read" list.
_REPLACES = {"likes": "dislikes", "dislikes": "likes", "has_read": "want_to_read"}


def _ns(user_id: str) -> tuple[str, str]:
    return (user_id, PROFILE)


def get_memories(user_id: str) -> list[dict]:
    """Every remembered fact for a user, grouped by KINDS order."""
    # NOTE: store.search() returns only 10 items unless you pass a limit.
    items = store.search(_ns(user_id), limit=200)
    order = list(KINDS)
    memories = [item.value for item in items]
    return sorted(
        memories,
        key=lambda m: (order.index(m["kind"]) if m["kind"] in order else 99, m["item"].casefold()),
    )


def save_memory(user_id: str, kind: str, item: str) -> None:
    """Save (or update) one fact about the reader."""
    item = item.strip()
    if not item:
        raise ValueError("Item cannot be empty.")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of: {', '.join(KINDS)}")

    store.put(_ns(user_id), f"{kind}:{item.casefold()}", {"kind": kind, "item": item})

    obsolete = _REPLACES.get(kind)
    if obsolete:
        store.delete(_ns(user_id), f"{obsolete}:{item.casefold()}")
