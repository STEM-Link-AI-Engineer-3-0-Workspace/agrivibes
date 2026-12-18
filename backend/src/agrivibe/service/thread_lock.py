"""Per-thread asynchronous locking for conversation writes and thread deletion.

Unlike short-lived farmer memory writes (`PostgresFarmerLock`, which uses
`pg_advisory_xact_lock` inside a brief transaction), a chat turn can span 30–120
seconds while waiting on LLM/tool calls. Holding a PostgreSQL transaction open
for that duration would leave connections `idle in transaction`, blocking VACUUM
and risking `idle_in_transaction_session_timeout` termination.

Therefore `PostgresThreadLock` uses session-level advisory locks
(`pg_advisory_lock` / `pg_advisory_unlock`) on an `autocommit=True` pooled
connection, paired with:
1. Combined pool budgeting via `PoolLockBudget` (minimum `pool.max_size >= 3`,
   enforcing `max_thread_locks + max_farmer_locks + reserved_query_connections <= max_size`
   so nested `thread_lock -> farmer_lock -> Store/Saver` operations can never exhaust
   the shared pool).
2. Process-local `PerThreadAsyncLock` to serialize same-thread waiters in one worker
   without checking out DB connections.
3. Deterministic, non-shielded cleanup on release: `pg_advisory_unlock` runs directly
   with a bounded timeout (no `asyncio.shield` background task that could race with
   connection disposal). On unlock failure, timeout, `False` return, or repeated
   `CancelledError`, the connection is definitively closed (`await conn.close()`) so
   `AsyncConnectionPool` discards it and PostgreSQL releases the advisory lock immediately.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Protocol

from agrivibe.service.farmer_lock import MIN_COMBINED_LOCK_POOL_SIZE, PoolLockBudget

DEFAULT_THREAD_LOCK_TIMEOUT_SECONDS = 10.0
DEFAULT_UNLOCK_TIMEOUT_SECONDS = 5.0


class ThreadLock(Protocol):
    """Protocol for per-thread asynchronous locks shared by chat turns and thread deletion."""

    def acquire(self, thread_id: str) -> AbstractAsyncContextManager[None]: ...


def thread_advisory_lock_key(thread_id: str) -> int:
    """Derive a deterministic signed 64-bit PostgreSQL advisory lock key for a thread.

    Uses a distinct domain prefix (`agrivibe:chat_thread:`) so thread lock keys never
    collide with farmer memory lock keys (`agrivibe:farmer_memory:`).
    """
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id must be a non-empty string.")
    digest = hashlib.sha256(f"agrivibe:chat_thread:{thread_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


@dataclass
class _LockEntry:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiters: int = 0


class PerThreadAsyncLock:
    """Reference-counted per-thread `asyncio.Lock` registry with automatic cleanup."""

    def __init__(self) -> None:
        self._entries: dict[str, _LockEntry] = {}

    @property
    def active_lock_count(self) -> int:
        """Number of thread IDs currently holding or waiting on a lock."""
        return len(self._entries)

    @asynccontextmanager
    async def acquire(self, thread_id: str) -> AsyncIterator[None]:
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("thread_id must be a non-empty string.")
        entry = self._entries.get(thread_id)
        if entry is None:
            entry = _LockEntry()
            self._entries[thread_id] = entry
        entry.waiters += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.waiters -= 1
            if entry.waiters == 0 and self._entries.get(thread_id) is entry:
                del self._entries[thread_id]


async def _release_advisory_lock_safely(
    conn: Any,
    lock_key: int,
    *,
    unlock_timeout: float = DEFAULT_UNLOCK_TIMEOUT_SECONDS,
) -> None:
    """Unlock a session-level advisory lock, closing the connection if cleanup is uncertain.

    Never spawns an `asyncio.shield` background task, so repeated cancellation cannot
    leave a background coroutine touching `conn` while it is closed or returned to the pool.
    """
    unlocked = False
    try:
        async with asyncio.timeout(unlock_timeout):
            cur = await conn.execute("SELECT pg_advisory_unlock(%s) AS unlocked", (lock_key,))
            row = await cur.fetchone()
            if isinstance(row, dict):
                unlocked = bool(row.get("unlocked"))
            elif isinstance(row, (tuple, list)) and row:
                unlocked = bool(row[0])
    except asyncio.CancelledError:
        with suppress(Exception):
            await conn.close()
        raise
    except Exception:  # noqa: BLE001 - close connection on any unlock failure to avoid leaking a locked session
        with suppress(Exception):
            await conn.close()
        return
    if not unlocked:
        with suppress(Exception):
            await conn.close()


class PostgresThreadLock:
    """Distributed per-thread lock backed by PostgreSQL session-level advisory locks.

    Never opens or holds a PostgreSQL transaction across the locked critical section,
    and guarantees that no pooled connection is ever returned while still holding a lock.
    Shares a `PoolLockBudget` with `PostgresFarmerLock` so nested lock acquisition cannot
    starve `AsyncPostgresStore` / `AsyncPostgresSaver` queries on the same pool.
    """

    def __init__(
        self,
        pool: Any,
        *,
        timeout: float = DEFAULT_THREAD_LOCK_TIMEOUT_SECONDS,
        max_concurrent_locks: int | None = None,
        unlock_timeout: float = DEFAULT_UNLOCK_TIMEOUT_SECONDS,
        lock_budget: PoolLockBudget | None = None,
    ) -> None:
        if pool is None:
            raise ValueError("PostgreSQL connection pool is required.")

        if lock_budget is not None:
            if lock_budget.pool is not pool:
                raise ValueError("lock_budget must belong to the same PostgreSQL connection pool.")
            if max_concurrent_locks is not None:
                raise ValueError("Cannot specify both max_concurrent_locks and lock_budget.")
            self._pool = pool
            self._timeout = timeout
            self._unlock_timeout = unlock_timeout
            self._lock_budget: PoolLockBudget | None = lock_budget
            self._max_concurrent_locks = lock_budget.max_thread_locks
            self._local_lock = PerThreadAsyncLock()
            self._semaphore = lock_budget.thread_semaphore
            return

        # When constructed standalone on a real pool with integer max_size, enforce
        # the combined-budget minimum (max_size >= 3) and conservative default (max_size // 3).
        pool_max_size = getattr(pool, "max_size", None)
        if isinstance(pool_max_size, int) and not isinstance(pool_max_size, bool):
            if pool_max_size < MIN_COMBINED_LOCK_POOL_SIZE:
                raise ValueError(
                    f"PostgreSQL pool max_size must be at least {MIN_COMBINED_LOCK_POOL_SIZE} "
                    "to support thread locks alongside farmer locks and Store/checkpointer queries."
                )
            budget = PoolLockBudget(pool, max_thread_locks=max_concurrent_locks)
            self._pool = pool
            self._timeout = timeout
            self._unlock_timeout = unlock_timeout
            self._lock_budget = budget
            self._max_concurrent_locks = budget.max_thread_locks
            self._local_lock = PerThreadAsyncLock()
            self._semaphore = budget.thread_semaphore
            return

        limit = 1 if max_concurrent_locks is None else max_concurrent_locks
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("max_concurrent_locks must be a positive integer.")

        self._pool = pool
        self._timeout = timeout
        self._unlock_timeout = unlock_timeout
        self._lock_budget = None
        self._max_concurrent_locks = limit
        self._local_lock = PerThreadAsyncLock()
        self._semaphore = asyncio.Semaphore(limit)

    @property
    def max_concurrent_locks(self) -> int:
        """Maximum concurrent PostgreSQL advisory-lock connections permitted by this lock instance."""
        return self._max_concurrent_locks

    @property
    def lock_budget(self) -> PoolLockBudget | None:
        """The combined `PoolLockBudget` governing this lock, when configured."""
        return self._lock_budget

    @asynccontextmanager
    async def acquire(self, thread_id: str) -> AsyncIterator[None]:
        lock_key = thread_advisory_lock_key(thread_id)
        conn: Any = None
        lock_acquired = False
        async with AsyncExitStack() as stack:
            try:
                async with asyncio.timeout(self._timeout):
                    await stack.enter_async_context(self._local_lock.acquire(thread_id))
                    await stack.enter_async_context(self._semaphore)
                    conn = await stack.enter_async_context(self._pool.connection(timeout=self._timeout))
                    await conn.execute("SELECT pg_advisory_lock(%s)", (lock_key,))
                    lock_acquired = True
            except BaseException:
                # If cancellation/timeout raced with pg_advisory_lock, discard the connection
                # rather than returning a potentially lock-holding connection to the pool.
                if conn is not None:
                    with suppress(Exception):
                        await conn.close()
                raise

            try:
                yield
            finally:
                if lock_acquired and conn is not None:
                    await _release_advisory_lock_safely(
                        conn,
                        lock_key,
                        unlock_timeout=self._unlock_timeout,
                    )
