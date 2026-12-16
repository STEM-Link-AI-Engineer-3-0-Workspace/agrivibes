"""Offline and real PostgreSQL 17 tests for PostgresFarmerLock pool-exhaustion safety."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from agrivibe.db.postgres import database_resources
from agrivibe.service.farmer_lock import PostgresFarmerLock
from agrivibe.service.memory import delete_farmer_memory


class _FakeBoundedPool:
    """Minimal async pool tracking active connections and transaction exits."""

    def __init__(self, *, max_size: int) -> None:
        self.max_size = max_size
        self.active_connections = 0
        self.peak_connections = 0
        self.tx_exits = 0
        self.executed_keys: list[int] = []

    @asynccontextmanager
    async def connection(self, *, timeout: float | None = None):
        self.active_connections += 1
        self.peak_connections = max(self.peak_connections, self.active_connections)
        pool = self

        class _Conn:
            @asynccontextmanager
            async def transaction(self):
                try:
                    yield
                finally:
                    pool.tx_exits += 1

            async def execute(self, sql: str, params):
                assert "pg_advisory_xact_lock" in sql
                pool.executed_keys.append(params[0])

        try:
            yield _Conn()
        finally:
            self.active_connections -= 1


# --- Offline unit tests ---


def test_postgres_farmer_lock_validates_pool_capacity_and_derives_semaphore_limit():
    with pytest.raises(ValueError, match="pool is required"):
        PostgresFarmerLock(None)
    with pytest.raises(ValueError, match="at least 2"):
        PostgresFarmerLock(_FakeBoundedPool(max_size=1))
    with pytest.raises(ValueError, match="strictly less than pool.max_size"):
        PostgresFarmerLock(_FakeBoundedPool(max_size=4), max_concurrent_locks=4)
    with pytest.raises(ValueError, match="positive integer"):
        PostgresFarmerLock(_FakeBoundedPool(max_size=4), max_concurrent_locks=0)
    with pytest.raises(ValueError, match="positive integer"):
        PostgresFarmerLock(_FakeBoundedPool(max_size=4), max_concurrent_locks=True)

    assert PostgresFarmerLock(_FakeBoundedPool(max_size=10)).max_concurrent_locks == 5
    assert PostgresFarmerLock(_FakeBoundedPool(max_size=2)).max_concurrent_locks == 1
    assert PostgresFarmerLock(_FakeBoundedPool(max_size=3)).max_concurrent_locks == 1


def test_same_farmer_waiters_occupy_only_one_connection_and_different_farmers_respect_semaphore():
    async def run():
        pool = _FakeBoundedPool(max_size=4)  # semaphore limit = 2
        lock = PostgresFarmerLock(pool)

        # 5 concurrent requests for the SAME farmer -> peak connections must be 1 (local lock first).
        async def same_farmer_work():
            async with lock.acquire("farmer-same"):
                await asyncio.sleep(0.01)

        await asyncio.gather(*(same_farmer_work() for _ in range(5)))
        assert pool.peak_connections == 1
        assert pool.active_connections == 0
        assert lock._local_lock.active_lock_count == 0
        assert lock._semaphore._value == 2

        # 6 concurrent requests for DIFFERENT farmers -> peak connections bounded to semaphore limit (2).
        pool.peak_connections = 0

        async def diff_farmer_work(idx: int):
            async with lock.acquire(f"farmer-{idx}"):
                await asyncio.sleep(0.01)

        await asyncio.gather(*(diff_farmer_work(i) for i in range(6)))
        assert pool.peak_connections == 2
        assert pool.active_connections == 0
        assert lock._local_lock.active_lock_count == 0
        assert lock._semaphore._value == 2

    asyncio.run(run())


def test_exception_and_cancellation_release_local_lock_semaphore_and_connection():
    async def run():
        pool = _FakeBoundedPool(max_size=4)
        lock = PostgresFarmerLock(pool)

        # Exception path
        with pytest.raises(RuntimeError, match="boom"):
            async with lock.acquire("farmer-err"):
                assert pool.active_connections == 1
                raise RuntimeError("boom")
        assert pool.active_connections == 0
        assert pool.tx_exits == 1
        assert lock._local_lock.active_lock_count == 0
        assert lock._semaphore._value == 2

        # Cancellation path
        entered = asyncio.Event()

        async def cancellable():
            async with lock.acquire("farmer-cancel"):
                entered.set()
                await asyncio.sleep(10)

        task = asyncio.create_task(cancellable())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert pool.active_connections == 0
        assert pool.tx_exits == 2
        assert lock._local_lock.active_lock_count == 0
        assert lock._semaphore._value == 2

    asyncio.run(run())


# --- Real PostgreSQL 17 integration tests ---


@pytest.mark.postgres
def test_postgres_small_pool_does_not_deadlock_under_over_capacity_concurrency(postgres_schema_url):
    """With a deliberately tiny max_size=2 pool, 6 concurrent locked Store ops complete with zero deadlocks."""

    async def run():
        async with database_resources(postgres_schema_url, min_size=1, max_size=2) as (pool, store, _cp):
            lock = PostgresFarmerLock(pool, timeout=5.0)
            assert lock.max_concurrent_locks == 1

            async def write_and_read(farmer_id: str, idx: int):
                async with lock.acquire(farmer_id):
                    await store.aput(("farmers", farmer_id), f"k-{idx}", {"idx": idx})
                    saved = await store.aget(("farmers", farmer_id), f"k-{idx}")
                    assert saved is not None and saved.value == {"idx": idx}

            # 6 concurrent tasks across 3 farmers on a max_size=2 pool (3x pool max_size).
            tasks = [
                write_and_read("farmer-a", 1),
                write_and_read("farmer-a", 2),
                write_and_read("farmer-b", 1),
                write_and_read("farmer-b", 2),
                write_and_read("farmer-c", 1),
                write_and_read("farmer-c", 2),
            ]
            await asyncio.gather(*tasks)

            # Verify deletion also completes cleanly on the same small pool.
            deleted_a = await delete_farmer_memory(store, "farmer-a", farmer_lock=lock)
            assert deleted_a == 2
            assert await store.asearch(("farmers", "farmer-a"), limit=10) == []
            assert len(await store.asearch(("farmers", "farmer-b"), limit=10)) == 2

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_advisory_lock_serializes_across_separate_lock_instances_and_releases_on_cancel(postgres_schema_url):
    """Two separate PostgresFarmerLock instances (simulating 2 workers) still mutually exclude in PostgreSQL."""

    async def run():
        async with database_resources(postgres_schema_url, min_size=2, max_size=6) as (pool, _store, _cp):
            worker_1_lock = PostgresFarmerLock(pool, timeout=5.0)
            worker_2_lock = PostgresFarmerLock(pool, timeout=5.0)

            active_in_critical_section = 0
            max_concurrent_in_cs = 0
            w1_entered = asyncio.Event()
            release_w1 = asyncio.Event()

            async def worker_1():
                nonlocal active_in_critical_section, max_concurrent_in_cs
                async with worker_1_lock.acquire("farmer-shared"):
                    active_in_critical_section += 1
                    max_concurrent_in_cs = max(max_concurrent_in_cs, active_in_critical_section)
                    w1_entered.set()
                    await release_w1.wait()
                    active_in_critical_section -= 1

            async def worker_2():
                nonlocal active_in_critical_section, max_concurrent_in_cs
                await w1_entered.wait()
                async with worker_2_lock.acquire("farmer-shared"):
                    active_in_critical_section += 1
                    max_concurrent_in_cs = max(max_concurrent_in_cs, active_in_critical_section)
                    active_in_critical_section -= 1

            t1 = asyncio.create_task(worker_1())
            t2 = asyncio.create_task(worker_2())
            await w1_entered.wait()
            # Give worker_2 a moment to hit PostgreSQL pg_advisory_xact_lock and block.
            await asyncio.sleep(0.05)
            assert not t2.done()
            release_w1.set()
            await asyncio.gather(t1, t2)
            assert max_concurrent_in_cs == 1

            # Cancellation of a lock holder releases the PostgreSQL advisory lock immediately.
            held = asyncio.Event()

            async def hold_forever():
                async with worker_1_lock.acquire("farmer-cancel-pg"):
                    held.set()
                    await asyncio.sleep(30)

            holder = asyncio.create_task(hold_forever())
            await held.wait()
            holder.cancel()
            with pytest.raises(asyncio.CancelledError):
                await holder

            # Worker 2 can immediately acquire the same farmer's advisory lock.
            async with worker_2_lock.acquire("farmer-cancel-pg"):
                pass

    asyncio.run(run())
