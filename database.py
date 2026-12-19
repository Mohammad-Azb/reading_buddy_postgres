"""PostgreSQL resources shared by the LangGraph app.

A single psycopg connection pool is shared by:
- PostgresSaver: per-thread graph checkpoints (conversation state / interrupts)
- PostgresStore: cross-thread user preferences (long-term memory)

The connection pool is cached per Python process so Streamlit reruns do not
create a new pool or re-run migrations on every interaction.
"""
from __future__ import annotations

import atexit
import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()


@dataclass(frozen=True)
class PostgresResources:
    """Long-lived database objects used by this process."""

    pool: ConnectionPool
    checkpointer: PostgresSaver
    store: PostgresStore


@lru_cache(maxsize=1)
def get_postgres_resources() -> PostgresResources:
    """Create and initialize the shared PostgreSQL resources once per process."""
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env and set it to "
            "your PostgreSQL connection string, for example:\n"
            "DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/reading_buddy"
        )

    # Both LangGraph Postgres integrations expect autocommit and dict-style
    # rows. prepare_threshold=0 avoids prepared-statement issues with pooled
    # connections that may be used by different graph operations.
    pool = ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=10,
        timeout=15,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        open=False,
    )

    try:
        pool.open()
        pool.wait(timeout=15)

        checkpointer = PostgresSaver(pool)
        store = PostgresStore(pool)

        # Create tables and apply any pending LangGraph migrations.
        # These setup methods are safe to call on an already initialized DB.
        checkpointer.setup()
        store.setup()
    except Exception as exc:
        pool.close()
        raise RuntimeError(
            "Could not connect to PostgreSQL or initialize the LangGraph tables. "
            "Check that the PostgreSQL service is running, the database exists, "
            "and DATABASE_URL contains the correct username, password, host, "
            "port, and database name."
        ) from exc

    atexit.register(pool.close)
    return PostgresResources(pool=pool, checkpointer=checkpointer, store=store)
