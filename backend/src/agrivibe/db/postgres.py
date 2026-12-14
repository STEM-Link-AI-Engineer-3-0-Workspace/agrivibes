"""PostgreSQL connection pool, LangGraph Store/Checkpointer lifecycle, and readiness probe."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

DATABASE_POOL_MIN_SIZE = 1
DATABASE_POOL_MAX_SIZE = 10
DATABASE_POOL_STARTUP_TIMEOUT_SECONDS = 10.0
DATABASE_PROBE_TIMEOUT_SECONDS = 2.0


@asynccontextmanager
async def database_resources(
    database_url: str,
    *,
    min_size: int = DATABASE_POOL_MIN_SIZE,
    max_size: int = DATABASE_POOL_MAX_SIZE,
    startup_timeout: float = DATABASE_POOL_STARTUP_TIMEOUT_SECONDS,
) -> AsyncIterator[tuple[AsyncConnectionPool, AsyncPostgresStore, AsyncPostgresSaver]]:
    """Open one shared AsyncConnectionPool and initialize LangGraph Store and Saver.

    Guarantees pool closure on normal shutdown or if wait()/setup() or downstream
    startup steps raise an exception.
    """
    pool = AsyncConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    async with pool:
        await pool.wait(timeout=startup_timeout)
        checkpointer = AsyncPostgresSaver(conn=pool)
        store = AsyncPostgresStore(conn=pool)
        await checkpointer.setup()
        await store.setup()
        yield pool, store, checkpointer


async def probe_database(
    pool: AsyncConnectionPool,
    timeout: float = DATABASE_PROBE_TIMEOUT_SECONDS,
) -> None:
    """Execute a lightweight bounded query to verify PostgreSQL readiness."""
    async with asyncio.timeout(timeout):
        async with pool.connection(timeout=timeout) as connection:
            await connection.execute("SELECT 1")
