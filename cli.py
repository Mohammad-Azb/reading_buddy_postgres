"""Terminal interface for the LangGraph Reading Buddy.

Run: python cli.py
"""
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from graph import graph
from memory import KINDS, get_memories
from threads import list_threads, upsert_thread
from util import extract_text, normalize_user_id

print("Reading Buddy (CLI) — type 'quit' to exit\n")

user_id = normalize_user_id(input("Your name (e.g. alice): ")) or "alice"

print(f"\nWhat I remember about '{user_id}':")
memories = get_memories(user_id)
for m in memories:
    print(f"  - {KINDS[m['kind']]}: {m['item']}")
if not memories:
    print("  (nothing yet)")

# Offer to reopen an earlier chat.
threads = list_threads(user_id)[:10]
thread_id = str(uuid.uuid4())
if threads:
    print("\nYour chats:")
    for i, t in enumerate(threads, 1):
        print(f"  {i}. {t['title']}  ({t.get('last_active', '')[:16]})")
    choice = input("Open a chat by number, or press Enter for a new one: ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(threads):
        thread_id = threads[int(choice) - 1]["thread_id"]

config = {"configurable": {"thread_id": thread_id}}
run_config = {**config, "recursion_limit": 15}  # stops runaway tool loops

# Replay the saved conversation if we reopened one.
for message in (graph.get_state(config).values or {}).get("messages", []):
    if isinstance(message, HumanMessage):
        print(f"You: {extract_text(message.content)}")
    elif isinstance(message, AIMessage) and not message.tool_calls:
        print(f"Bot: {extract_text(message.content)}")
print()

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in {"quit", "exit"}:
        break
    if not user_input:
        continue

    result = graph.invoke(
        {
            "messages": [("user", user_input)],
            "user_id": user_id,
            "search_results": [],
        },
        config=run_config,
    )
    upsert_thread(user_id, thread_id, user_input)

    # A run can pause for human approval. Resume until the graph finishes.
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n[HUMAN REVIEW NEEDED] {payload['message']}")
        answer = input("Approve? (y/n): ").strip().lower()
        result = graph.invoke(
            Command(resume={"approved": answer == "y"}),
            config=run_config,
        )

    print(f"Bot: {extract_text(result['messages'][-1].content)}")

    # Show that append_unique has accumulated one copy of each tool output.
    snapshot = graph.get_state(config)
    result_count = len((snapshot.values or {}).get("search_results", []))
    print(f"[Custom reducer] {result_count} unique tool result(s) in this thread.\n")
