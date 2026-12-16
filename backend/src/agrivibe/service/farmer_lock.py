"""Per-farmer asynchronous locking for farmer memory reads, merges, writes, and deletes.

Provides:
- `PerFarmerAsyncLock`: in-process `asyncio.Lock` synchronization for single-process
  development/testing when PostgreSQL is not configured.
- `PostgresFarmerLock`: cross-worker distributed synchronization using PostgreSQL
  transaction-scoped advisory locks (`pg_advisory_xact_lock`), guaranteeing automatic
  lock release on normal completion, exception, or `asyncio.CancelledError`.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_FARMER_LOCK_TIMEOUT_SECONDS = 10.0
MIN_COMBINED_LOCK_POOL_SIZE = 3


class PoolLockBudget:
    """Combined connection-pool concurrency budget shared by `PostgresThreadLock` and `PostgresFarmerLock`.

    Because a single `/chat` turn can hold a thread lock (outer) while acquiring a farmer
    memory lock (inner) AND executing `AsyncPostgresStore` / `AsyncPostgresSaver` queries on
    the same `AsyncConnectionPool`, sizing each lock's semaphore independently to `max_size // 2`
    can exhaust all pooled connections and deadlock on Store/Saver queries.

    Enforces the invariant:
        max_thread_locks + max_farmer_locks + reserved_query_connections <= pool.max_size
        with max_thread_locks >= 1, max_farmer_locks >= 1, reserved_query_connections >= 1.

    Minimum pool size: `MIN_COMBINED_LOCK_POOL_SIZE = 3` (1 thread lock + 1 farmer lock + 1 query).
    On the default production pool (`max_size = 10`), defaults to:
        max_thread_locks = 3, max_farmer_locks = 3, reserved_query_connections = 4.

    Lock-ordering discipline: always acquire `PostgresThreadLock` BEFORE `PostgresFarmerLock`,
    never the reverse. Separate semaphores guarantee holding a thread lock never blocks an
    inner farmer lock, while their sum is strictly bounded below `pool.max_size`.
    """

    def __init__(
        self,
        pool: Any,
        *,
        max_thread_locks: int | None = None,
        max_farmer_locks: int | None = None,
        min_reserved_query_connections: int = 1,
    ) -> None:
        if pool is None:
            raise ValueError("PostgreSQL connection pool is required.")
        if (
            isinstance(min_reserved_query_connections, bool)
            or not isinstance(min_reserved_query_connections, int)
            or min_reserved_query_connections < 1
        ):
            raise ValueError("min_reserved_query_connections must be a positive integer.")

        pool_max_size = getattr(pool, "max_size", None)
        if not isinstance(pool_max_size, int) or isinstance(pool_max_size, bool):
            raise ValueError("PostgreSQL pool must expose an integer max_size for combined lock budgeting.")
        if pool_max_size < MIN_COMBINED_LOCK_POOL_SIZE:
            raise ValueError(
                f"PostgreSQL pool max_size must be at least {MIN_COMBINED_LOCK_POOL_SIZE} to support "
                "combined thread locks, farmer locks, and Store/checkpointer queries."
            )

        default_each = max(1, pool_max_size // 3)
        t_limit = default_each if max_thread_locks is None else max_thread_locks
        f_limit = default_each if max_farmer_locks is None else max_farmer_locks

        for name, val in (("max_thread_locks", t_limit), ("max_farmer_locks", f_limit)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer.")

        if t_limit + f_limit + min_reserved_query_connections > pool_max_size:
            raise ValueError(
                f"Combined lock budget ({t_limit} thread + {f_limit} farmer + "
                f"{min_reserved_query_connections} reserved query connections) exceeds "
                f"pool max_size ({pool_max_size})."
            )

        self._pool = pool
        self._pool_max_size = pool_max_size
        self._max_thread_locks = t_limit
        self._max_farmer_locks = f_limit
        self._reserved_query_connections = pool_max_size - (t_limit + f_limit)
        self.thread_semaphore = asyncio.Semaphore(t_limit)
        self.farmer_semaphore = asyncio.Semaphore(f_limit)

    @property
    def pool(self) -> Any:
        return self._pool

    @property
    def pool_max_size(self) -> int:
        return self._pool_max_size

    @property
    def max_thread_locks(self) -> int:
        return self._max_thread_locks

    @property
    def max_farmer_locks(self) -> int:
        return self._max_farmer_locks

    @property
    def reserved_query_connections(self) -> int:
        return self._reserved_query_connections


class FarmerLock(Protocol):
    """Protocol for per-farmer asynchronous locks shared by memory writers and deleters."""

    def acquire(self, user_id: str) -> AbstractAsyncContextManager[None]: ...


def farmer_advisory_lock_key(user_id: str) -> int:
    """Derive a deterministic signed 64-bit PostgreSQL advisory lock key for a farmer."""
    digest = hashlib.sha256(f"agrivibe:farmer_memory:{user_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


@dataclass
class _LockEntry:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiters: int = 0


class PerFarmerAsyncLock:
    """Reference-counted per-farmer `asyncio.Lock` registry with automatic cleanup."""

    def __init__(self) -> None:
        self._entries: dict[str, _LockEntry] = {}

    @property
    def active_lock_count(self) -> int:
        """Number of farmer IDs currently holding or waiting on a lock."""
        return len(self._entries)

    @asynccontextmanager
    async def acquire(self, user_id: str) -> AsyncIterator[None]:
        entry = self._entries.get(user_id)
        if entry is None:
            entry = _LockEntry()
            self._entries[user_id] = entry
        entry.waiters += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.waiters -= 1
            if entry.waiters == 0 and self._entries.get(user_id) is entry:
                del self._entries[user_id]


class PostgresFarmerLock:
    """Distributed per-farmer lock backed by PostgreSQL transaction-level advisory locks.

    Enforces a strict resource acquisition order to prevent nested connection-pool exhaustion:
    1. Process-local `PerFarmerAsyncLock` (prevents same-farmer waiters from occupying DB connections).
    2. Bounded `asyncio.Semaphore(max(1, pool.max_size // 2))` (caps concurrent advisory-lock connections).
    3. Pooled PostgreSQL connection (`pool.connection()`).
    4. Transaction-scoped PostgreSQL advisory lock (`conn.transaction()` + `pg_advisory_xact_lock`).

    Locks and connections are released automatically in LIFO order on normal exit, exceptions,
    or `asyncio.CancelledError`. Never falls back silently to process-local locking.
    """

    def __init__(
        self,
        pool: Any,
        *,
        timeout: float = DEFAULT_FARMER_LOCK_TIMEOUT_SECONDS,
        max_concurrent_locks: int | None = None,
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
            self._lock_budget = lock_budget
            self._max_concurrent_locks = lock_budget.max_farmer_locks
            self._local_lock = PerFarmerAsyncLock()
            self._semaphore = lock_budget.farmer_semaphore
            return

        pool_max_size = getattr(pool, "max_size", None)
        if isinstance(pool_max_size, int) and not isinstance(pool_max_size, bool):
            if pool_max_size < 2:
                raise ValueError(
                    "PostgreSQL pool max_size must be at least 2 to support advisory locks alongside Store queries."
                )
            derived_limit = max(1, pool_max_size // 2)
        else:
            derived_limit = 1

        if max_concurrent_locks is not None:
            if (
                isinstance(max_concurrent_locks, bool)
                or not isinstance(max_concurrent_locks, int)
                or max_concurrent_locks < 1
            ):
                raise ValueError("max_concurrent_locks must be a positive integer.")
            if (
                isinstance(pool_max_size, int)
                and not isinstance(pool_max_size, bool)
                and max_concurrent_locks >= pool_max_size
            ):
                raise ValueError("max_concurrent_locks must be strictly less than pool.max_size.")
            limit = max_concurrent_locks
        else:
            limit = derived_limit

        self._pool = pool
        self._timeout = timeout
        self._lock_budget = None
        self._max_concurrent_locks = limit
        self._local_lock = PerFarmerAsyncLock()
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
    async def acquire(self, user_id: str) -> AsyncIterator[None]:
        lock_key = farmer_advisory_lock_key(user_id)
        async with AsyncExitStack() as stack:
            async with asyncio.timeout(self._timeout):
                await stack.enter_async_context(self._local_lock.acquire(user_id))
                await stack.enter_async_context(self._semaphore)
                conn = await stack.enter_async_context(self._pool.connection(timeout=self._timeout))
                await stack.enter_async_context(conn.transaction())
                await conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
            yield
