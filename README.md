# 📚 Reading Buddy — LangGraph + PostgreSQL

A book-recommendation assistant that searches and scrapes the web for books,
authors and reviews, remembers each reader's profile (likes, dislikes, books
read, to-read list, goals), and asks for approval before saving anything. It
is built to demonstrate LangGraph state, reducers, tools, checkpointing,
long-term memory and human-in-the-loop interrupts. A built-in **Database tab**
lets you watch the PostgreSQL tables change as you chat.

## What you can do in the app

- **Type your name** in the sidebar. Your reading profile and your past chats
  are looked up by that name (case-insensitive: "Alice" = "alice").
- **Reopen old chats.** Every chat you've started is listed under *Your chats*.
  Click one to load its messages from PostgreSQL and keep talking where you
  left off (a pending approval comes back too).
- **Build a reading profile.** Say "I loved Dune", "I just finished Emma",
  "I want to read Piranesi" or "my goal is 20 books this year". The graph
  pauses and asks you to approve before saving.
- **Watch the database.** The 🗄️ Database tab shows every LangGraph table,
  highlights new rows with 🆕, and decodes a conversation step by step.

## Concepts → where to find them

| Concept | File | What to look at |
|---|---|---|
| Messages | `state.py` | `messages` uses LangGraph's built-in `add_messages` reducer. |
| Custom reducer | `state.py`, `graph.py` | `append_unique` merges tool outputs into `search_results` without exact duplicates. |
| Short-term memory | `database.py`, `graph.py` | `PostgresSaver` persists each conversation (and pending interrupts) per `thread_id`. |
| Long-term memory | `memory.py` | `PostgresStore` keeps the reading profile in namespace `(user_id, "reading_profile")`, shared across all of a user's chats. |
| Finding old chats | `threads.py` | The checkpointer knows threads but not their owner, so a small index lives in the store under `(user_id, "threads")`. |
| Human-in-the-loop | `graph.py`, `app.py`, `cli.py` | `interrupt()` pauses before a memory is saved; `Command(resume=...)` continues. |
| Tools | `tools.py`, `graph.py` | `search_web` and `scrape_page` run via `ToolNode`; `propose_memory` is an inert "signal" tool routed to the review node. |
| Inspecting the DB | `db_viewer.py` | Read-only SELECTs plus `graph.get_state_history` for a decoded view. |

## How the graph is wired

```text
START -> agent -> (route) -> tools --------┐
                     |        |             |
                     |        +-> agent     |
                     |                      |
                     +-> human_review -> agent
                     |
                     +-> END
```

## The database tables

| Table | Written by | What a row is |
|---|---|---|
| `store` | PostgresStore | One remembered fact (reading profile) or one entry of the chat index. |
| `checkpoints` | PostgresSaver | One snapshot of a conversation after a graph step. |
| `checkpoint_blobs` | PostgresSaver | A serialized state value (e.g. `messages`) at a version. |
| `checkpoint_writes` | PostgresSaver | A node's pending update, saved before the step commits (this is what makes interrupts resumable). |

## 1. Create a PostgreSQL database

Use a **new, empty** database for this project (so old Healthy Food Buddy
chats don't mix into the Database tab):

```bash
psql -U postgres -h localhost -p 5432 -c "CREATE DATABASE reading_buddy;"
```

(or right-click **Databases → Create → Database** in pgAdmin). The LangGraph
tables are created automatically on first start.

## 2. Configure and install

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` and `DATABASE_URL`
(URL-encode special characters in the password).

## 3. Run

```bash
streamlit run app.py      # web UI
python cli.py             # terminal version (also lets you reopen old chats)
```

## Try it

1. Ask: `Recommend a cozy fantasy novel like The Hobbit.` The graph searches,
   scrapes a page, and answers from what it read.
2. Say: `I loved Dune.` Approve the prompt; it appears under **Reading profile**.
3. Open the **Database** tab: the new `store` row and the new `checkpoints`
   rows are marked 🆕. Scroll to *This conversation, step by step*.
4. Click **New chat**, then reopen the first chat from the sidebar and keep
   talking. Your profile is the same in both: it lives in `store`, not in a thread.
5. Change the name to `bob`: separate profile, separate chats.

## Notes and limits

- The user name is not authentication. Anyone who types a name sees that
  reader's data. Fine for a local demo; add real auth before exposing it.
- The Database tab is read-only, but "Everything" shows all users' rows.
- `scrape_page` fetches arbitrary URLs the model chooses; don't expose this
  app publicly without validating URLs server-side.
- `store.search()` returns only 10 items unless you pass `limit`; this project
  passes `limit=200` for profiles and chat lists.
