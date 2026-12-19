"""LangGraph state and reducers.

A reducer controls how a node's update is merged into an existing state
field. `messages` uses LangGraph's built-in add_messages reducer, while
`search_results` uses append_unique, a small custom reducer defined here.
"""
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def append_unique(existing: list[str] | None, new: list[str] | None) -> list[str]:
    """Append non-empty strings once, preserving the order they first appeared.

    LangGraph calls this as: append_unique(current_value, node_update_value).
    Returning the merged value means later tool runs add to the conversation's
    search log instead of replacing the previous results.
    """
    merged = list(existing or [])
    seen = set(merged)

    for item in new or []:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if item and item not in seen:
            merged.append(item)
            seen.add(item)

    return merged


class State(TypedDict):
    # The built-in reducer appends messages and handles message-ID updates.
    messages: Annotated[list[AnyMessage], add_messages]

    # Namespace key used to isolate long-term preferences between users.
    user_id: str

    # Custom reducer: distinct web-search / scraped-page outputs accumulated
    # across turns of this thread. A brand-new thread starts with an empty log.
    search_results: Annotated[list[str], append_unique]
