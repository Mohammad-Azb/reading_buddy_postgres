"""LangGraph workflow for the Reading Buddy.

Short-term memory (messages, reducer state, pending interrupts) is persisted
by PostgresSaver for each thread_id. Long-term memory (the reader's profile)
is persisted by PostgresStore and shared across a user's different threads.
"""
import time

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from config import llm
from database import get_postgres_resources
from memory import KINDS, get_memories, save_memory
from state import State
from tools import ALL_TOOLS, SEARCH_TOOLS
from util import extract_text

llm_with_tools = llm.bind_tools(ALL_TOOLS)
search_tool_node = ToolNode(SEARCH_TOOLS)

SYSTEM_PROMPT = """You are Reading Buddy, a friendly assistant for book lovers. \
You help people discover books, learn about authors, series and genres, and \
plan what to read next.

SCOPE (highest priority, overrides everything below): you ONLY discuss books, \
reading, authors, genres, publishing and reading habits. For anything else — \
programming, error messages or logs, setup help, homework, news, health, \
this app itself — do NOT answer, explain or troubleshoot, even if the answer \
looks easy and even if you answered something similar earlier in this chat. \
Reply with one or two friendly sentences saying you're here for books and \
reading, and offer a book-related alternative. Never use tools for such messages.

- Use `search_web` to find books, reviews or author info. Write ONE specific \
query built from the reader's own themes and genre terms (e.g. "science fantasy \
novels where magic meets technology"), not a generic "books like X" list unless \
they asked for that. Then read at most two promising pages with `scrape_page` \
and answer. Base specifics (plot, publication info, ratings) on what you \
retrieved and never invent titles. If the results are off-topic, say so and \
answer from what you know, clearly flagged as unverified, instead of searching \
again and again.
- When you recommend a book, always give the title and author. Keep answers \
short and practical: 3-5 picks unless asked for more.
- Never recommend books the reader has already read or says they dislike.
- If the reader clearly states something lasting about their reading life — \
they like/dislike a book, author or genre (likes/dislikes), finished a book \
(has_read), want to read something (want_to_read), or set a reading goal \
(goal) — call `propose_memory` with the kind and the item. Call it ALONE, \
not combined with other tool calls in the same turn.

What you already remember about this reader:
{memories}
"""

OFF_TOPIC_REPLY = (
    "I'm Reading Buddy, so I can only help with books and reading: recommendations, "
    "authors, genres and your reading list. Ask me about a book you're curious about, "
    "or tell me what you'd like to read next! 📚"
)

# Pasted logs, tracebacks and setup questions are never about books.
_OFF_TOPIC_MARKERS = (
    "traceback", "site-packages", "callback:", "stack trace", "pip install",
    "env var", "environment variable", "api key", ".py:", "langsmith",
    "streamlit", "postgres", "localhost:",
)
_MAX_CHARS = 2000  # a message this long is a paste, not a reading question


def looks_off_topic(text: str) -> bool:
    lowered = text.lower()
    return len(text) > _MAX_CHARS or any(marker in lowered for marker in _OFF_TOPIC_MARKERS)


SKIPPED = "Not run: propose_memory must be called alone. Call this tool again in a separate step."


def _format_memories(memories: list[dict]) -> str:
    if not memories:
        return "(nothing yet)"
    lines = []
    for kind in KINDS:
        items = [m["item"] for m in memories if m["kind"] == kind]
        if items:
            lines.append(f"- {kind.replace('_', ' ')}: " + "; ".join(items))
    return "\n".join(lines) or "(nothing yet)"


def guard_node(state: State) -> dict:
    """Answer obvious off-topic pastes with a fixed reply, without calling the model."""
    last = state["messages"][-1]
    if looks_off_topic(extract_text(last.content)):
        print("[guard] off-topic message blocked, no model call", flush=True)
        return {"messages": [AIMessage(content=OFF_TOPIC_REPLY)]}
    return {"messages": []}


def route_after_guard(state: State) -> str:
    return END if isinstance(state["messages"][-1], AIMessage) else "agent"


def agent_node(state: State) -> dict:
    memories = get_memories(state["user_id"])
    system = SystemMessage(content=SYSTEM_PROMPT.format(memories=_format_memories(memories)))
    started = time.perf_counter()
    response = llm_with_tools.invoke([system] + state["messages"])
    print(
        f"[agent] model call: {time.perf_counter() - started:.1f}s, "
        f"tool calls requested: {[c['name'] for c in response.tool_calls]}",
        flush=True,
    )
    return {"messages": [response]}


def route_after_agent(state: State) -> str:
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return END
    if any(call["name"] == "propose_memory" for call in last.tool_calls):
        return "human_review"
    return "tools"


def tools_node(state: State, config: RunnableConfig) -> dict:
    """Execute search tools and update the custom reducer channel.

    ToolNode returns ToolMessages for the LLM. We additionally extract a
    compact, human-readable log from those messages and return it under
    `search_results`. State.search_results is annotated with append_unique,
    so LangGraph merges this list with earlier results instead of replacing it.
    """
    started = time.perf_counter()
    tool_updates = search_tool_node.invoke(state, config)
    tool_messages = tool_updates.get("messages", [])
    print(
        f"[tools] {[getattr(m, 'name', '?') for m in tool_messages]}: "
        f"{time.perf_counter() - started:.1f}s",
        flush=True,
    )

    reducer_updates: list[str] = []
    for message in tool_messages:
        tool_name = getattr(message, "name", None)
        if tool_name not in {"search_web", "scrape_page"}:
            continue

        content = extract_text(getattr(message, "content", "")).strip()
        if content:
            # The full output stays in the ToolMessage for the LLM. Keep a
            # shorter copy in the reducer channel as a visible search history.
            reducer_updates.append(f"{tool_name}\n{content[:1600]}")

    return {
        "messages": tool_messages,
        "search_results": reducer_updates,
    }


def human_review_node(state: State, config: RunnableConfig) -> dict:
    last = state["messages"][-1]
    call = next(c for c in last.tool_calls if c["name"] == "propose_memory")
    kind = call["args"].get("kind")
    item = str(call["args"].get("item", "")).strip()

    if kind not in KINDS or not item:
        note = f"Invalid memory (kind={kind!r}, item={item!r}); nothing was saved."
    else:
        # Pause the graph until the user resumes it with Command(resume=...).
        # NOTE: on resume this node restarts from the top, so everything above
        # this line must be safe to run twice (no side effects).
        decision = interrupt(
            {
                "type": "memory_approval",
                "kind": kind,
                "item": item,
                "message": f"Save to your reading profile — {KINDS[kind]}: “{item}”?",
            }
        )
        if decision.get("approved"):
            save_memory(state["user_id"], kind, item)
            note = f"Saved to the reader's profile: {kind.replace('_', ' ')} — {item}."
        else:
            note = "Okay, I won't save that."

    # Every model tool call must get a ToolMessage with its matching ID,
    # including any extra calls the model combined with propose_memory.
    replies = [
        ToolMessage(content=note if c["id"] == call["id"] else SKIPPED, tool_call_id=c["id"])
        for c in last.tool_calls
    ]
    return {"messages": replies}


builder = StateGraph(State)
builder.add_node("guard", guard_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)
builder.add_node("human_review", human_review_node)

builder.add_edge(START, "guard")
builder.add_conditional_edges("guard", route_after_guard, {"agent": "agent", END: END})
builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {"tools": "tools", "human_review": "human_review", END: END},
)
builder.add_edge("tools", "agent")
builder.add_edge("human_review", "agent")

# Initialize one shared pool, run migrations, then attach both persistent
# backends to the graph.
postgres = get_postgres_resources()
graph = builder.compile(checkpointer=postgres.checkpointer, store=postgres.store)
