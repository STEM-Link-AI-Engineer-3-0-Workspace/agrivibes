"""Case 4: where the orchestrator's memory lives.

With DATABASE_URL set, the long-term store (farmer facts) and the checkpointer (conversations) are
Postgres tables, so both survive a backend restart. Without it they live in process memory, as in the
baseline: fine for tests and a laptop, lost on restart.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore


@asynccontextmanager
async def open_memory(database_url: str | None) -> AsyncIterator[tuple[BaseStore, BaseCheckpointSaver]]:
    """Opens the store and the checkpointer for the app's lifetime, and closes them at shutdown.

    Args:
        database_url: A Postgres URL (postgresql://user:password@host:5432/db), or None for in-memory.

    Yields:
        (store, checkpointer).
    """
    if not database_url:
        yield InMemoryStore(), InMemorySaver()
        return
    # Imported here so the in-memory path (tests, laptop) does not need a Postgres driver loaded.
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.store.postgres import AsyncPostgresStore
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    # autocommit and dict rows are what both LangGraph classes expect; prepare_threshold=0 keeps it
    # working behind connection poolers such as PgBouncer.
    pool = AsyncConnectionPool(
        conninfo=database_url,
        max_size=10,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open(wait=True, timeout=30)
    try:
        store, checkpointer = AsyncPostgresStore(pool), AsyncPostgresSaver(pool)
        await store.setup()  # creates or migrates the tables; safe to run on every start
        await checkpointer.setup()
        yield store, checkpointer
    finally:
        await pool.close()
