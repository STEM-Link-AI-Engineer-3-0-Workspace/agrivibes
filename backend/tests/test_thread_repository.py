"""Phase 4.4.2: Offline and PostgreSQL 17 tests for thread repository, thread lock, and history reconstruction."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.store import DEFAULT_THREAD_TITLE, PostgresAuthStore, derive_thread_title
from agrivibe.db.postgres import database_resources
from agrivibe.service.chatting import ChatService
from agrivibe.service.farmer_lock import (
    MIN_COMBINED_LOCK_POOL_SIZE,
    PoolLockBudget,
    PostgresFarmerLock,
    farmer_advisory_lock_key,
)
from agrivibe.service.history import (
    RETURN_DIRECT_TOOLS,
    reconstruct_turns_from_checkpoint,
    reconstruct_turns_from_messages,
)
from agrivibe.service.thread_lock import (
    PerThreadAsyncLock,
    PostgresThreadLock,
    thread_advisory_lock_key,
)
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat

_TEST_KEY = bytes(range(32))


def _cipher() -> AuthSecretCipher:
    return AuthSecretCipher(active_key_id="k1", active_key=_TEST_KEY)


# --- Offline unit tests ---


def test_derive_thread_title_normalizes_whitespace_truncates_and_falls_back():
    assert derive_thread_title(None) == DEFAULT_THREAD_TITLE
    assert derive_thread_title("   \n\t  ") == DEFAULT_THREAD_TITLE
    assert derive_thread_title("  My   paddy\nfield   in   Kurunegala ") == "My paddy field in Kurunegala"
    long_msg = "A" * 100
    titled = derive_thread_title(long_msg, max_length=20)
    assert len(titled) == 20
    assert titled.endswith("…")


def test_thread_advisory_lock_key_is_deterministic_and_disjoint_from_farmer_key():
    assert thread_advisory_lock_key("thread-1") == thread_advisory_lock_key("thread-1")
    assert thread_advisory_lock_key("thread-1") != thread_advisory_lock_key("thread-2")
    assert thread_advisory_lock_key("same-id") != farmer_advisory_lock_key("same-id")
    with pytest.raises(ValueError):
        thread_advisory_lock_key("   ")


def test_per_thread_async_lock_serializes_same_thread_and_allows_parallel_threads():
    lock = PerThreadAsyncLock()
    events: list[str] = []
    entered_t1 = asyncio.Event()
    parallel_started = asyncio.Event()

    async def worker_same(label: str, wait_event: asyncio.Event | None = None):
        async with lock.acquire("thread-A"):
            events.append(f"{label}:start")
            if wait_event is not None:
                wait_event.set()
            await asyncio.sleep(0.02)
            events.append(f"{label}:end")

    async def worker_other():
        await entered_t1.wait()
        async with lock.acquire("thread-B"):
            parallel_started.set()

    async def run():
        await asyncio.gather(
            worker_same("w1", entered_t1),
            worker_same("w2"),
            worker_other(),
        )

    asyncio.run(run())
    assert parallel_started.is_set()
    assert events in (
        ["w1:start", "w1:end", "w2:start", "w2:end"],
        ["w2:start", "w2:end", "w1:start", "w1:end"],
    )
    assert lock.active_lock_count == 0


def test_reconstruct_turns_preserves_order_excludes_system_and_tracks_tools():
    messages = [
        SystemMessage(content="Internal system prompt - never expose"),
        HumanMessage(content="Is my Minneriya field stressed?"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "ask_farm_context_agent", "args": {"q": "ndvi"}, "id": "c1"},
                {"name": "ask_weather_agent", "args": {"q": "rain"}, "id": "c2"},
            ],
        ),
        ToolMessage(content="NDVI declined 15%.", tool_call_id="c1", name="ask_farm_context_agent"),
        ToolMessage(content="No rain expected.", tool_call_id="c2", name="ask_weather_agent"),
        AIMessage(content="Your Minneriya field shows stress due to low rain."),
        SystemMessage(content="Another system message"),
        HumanMessage(content="Should I spray fungicide this week?"),
        AIMessage(
            content="",
            tool_calls=[{"name": "ask_advisory_agent", "args": {"q": "spray"}, "id": "c3"}],
        ),
        # return_direct ToolMessage terminates turn directly
        ToolMessage(content="Wait until after scouting before spraying.", tool_call_id="c3", name="ask_advisory_agent"),
    ]
    checkpoint = SimpleNamespace(
        checkpoint={
            "channel_values": {
                "messages": messages,
                "requirements": {"field_id": "SL-PADDY-MINNERIYA", "crop": "rice"},
                "findings": {"weather": {"summary": "Dry week", "data": {"rain_mm": 0}}},
            }
        }
    )

    turns = reconstruct_turns_from_checkpoint(checkpoint)
    assert len(turns) == 2

    # Turn 1: earlier turn gets no fabricated findings/requirements; system messages excluded.
    assert turns[0].message == "Is my Minneriya field stressed?"
    assert turns[0].answer == "Your Minneriya field shows stress due to low rain."
    assert turns[0].tools_called == ["ask_farm_context_agent", "ask_weather_agent"]
    assert turns[0].requirements is None
    assert turns[0].findings == {}
    assert turns[0].complete is True

    # Turn 2: return_direct ToolMessage answer + latest requirements/findings.
    assert turns[1].message == "Should I spray fungicide this week?"
    assert turns[1].answer == "Wait until after scouting before spraying."
    assert turns[1].tools_called == ["ask_advisory_agent"]
    assert turns[1].requirements == {"field_id": "SL-PADDY-MINNERIYA", "crop": "rice"}
    assert "weather" in turns[1].findings
    assert turns[1].complete is True


def test_reconstruct_turns_handles_incomplete_and_interrupted_turns_without_fabricating():
    # Case 1: Human message with no assistant response yet.
    turns_only_human = reconstruct_turns_from_messages([HumanMessage(content="Hello?")])
    assert len(turns_only_human) == 1
    assert turns_only_human[0].message == "Hello?"
    assert turns_only_human[0].answer == ""
    assert turns_only_human[0].complete is False

    # Case 2: Interrupted after AI emitted a tool call with no ToolMessage or final AI answer.
    turns_mid_tool = reconstruct_turns_from_messages(
        [
            HumanMessage(content="Check weather"),
            AIMessage(content="", tool_calls=[{"name": "ask_weather_agent", "args": {}, "id": "c1"}]),
        ]
    )
    assert len(turns_mid_tool) == 1
    assert turns_mid_tool[0].tools_called == ["ask_weather_agent"]
    assert turns_mid_tool[0].answer == ""
    assert turns_mid_tool[0].complete is False

    # Case 3: Empty / None checkpoint.
    assert reconstruct_turns_from_checkpoint(None) == []
    assert reconstruct_turns_from_checkpoint({"channel_values": {"messages": []}}) == []


@pytest.mark.parametrize(
    "tool_name, tool_content",
    [
        ("save_requirements", "Saved requirements: FIELD-001"),
        ("list_fields", '{"fields": ["SL-PADDY-MINNERIYA"]}'),
        ("ask_weather_agent", "Summary: 12mm rain forecast"),
        ("ask_farm_context_agent", "Summary: NDVI declined 10%"),
        (None, "Unnamed internal tool output"),
    ],
)
def test_reconstruct_turns_rejects_non_return_direct_trailing_tool_messages(tool_name, tool_content):
    assert RETURN_DIRECT_TOOLS == frozenset({"ask_advisory_agent"})
    turns = reconstruct_turns_from_messages(
        [
            HumanMessage(content="Check my field"),
            AIMessage(content="", tool_calls=[{"name": tool_name or "internal_tool", "args": {}, "id": "c1"}]),
            ToolMessage(content=tool_content, tool_call_id="c1", name=tool_name),
        ]
    )
    assert len(turns) == 1
    assert turns[0].answer == ""
    assert turns[0].complete is False


def test_reconstruct_turns_handles_empty_direct_tool_output():
    turns = reconstruct_turns_from_messages(
        [
            HumanMessage(content="Should I spray?"),
            AIMessage(content="", tool_calls=[{"name": "ask_advisory_agent", "args": {}, "id": "c1"}]),
            ToolMessage(content="   ", tool_call_id="c1", name="ask_advisory_agent"),
        ]
    )
    assert len(turns) == 1
    assert turns[0].answer == ""
    assert turns[0].complete is False


def test_pool_lock_budget_validation_and_defaults():
    pool_10 = SimpleNamespace(max_size=10)
    budget_10 = PoolLockBudget(pool_10)
    assert budget_10.max_thread_locks == 3
    assert budget_10.max_farmer_locks == 3
    assert budget_10.reserved_query_connections == 4

    pool_3 = SimpleNamespace(max_size=MIN_COMBINED_LOCK_POOL_SIZE)
    budget_3 = PoolLockBudget(pool_3)
    assert budget_3.max_thread_locks == 1
    assert budget_3.max_farmer_locks == 1
    assert budget_3.reserved_query_connections == 1

    # Pool too small for combined thread + farmer + query connections must be rejected.
    with pytest.raises(ValueError, match="at least 3"):
        PoolLockBudget(SimpleNamespace(max_size=2))
    with pytest.raises(ValueError, match="at least 3"):
        PostgresThreadLock(SimpleNamespace(max_size=2))

    # Over-budget custom allocation leaving <1 query connection must be rejected.
    with pytest.raises(ValueError, match="exceeds pool max_size"):
        PoolLockBudget(pool_3, max_thread_locks=2, max_farmer_locks=1)

    # Mismatched pools must be rejected.
    other_pool = SimpleNamespace(max_size=10)
    with pytest.raises(ValueError, match="same PostgreSQL connection pool"):
        PostgresThreadLock(other_pool, lock_budget=budget_10)
    with pytest.raises(ValueError, match="same PostgreSQL connection pool"):
        PostgresFarmerLock(other_pool, lock_budget=budget_10)


def test_thread_lock_cleanup_handles_normal_exception_unlock_error_timeout_and_repeated_cancel():
    class _FakeCursor:
        def __init__(self, row):
            self._row = row

        async def fetchone(self):
            return self._row

    class _FakeConn:
        def __init__(self, *, unlock_behavior: str = "ok", unlock_started: asyncio.Event | None = None):
            self.unlock_behavior = unlock_behavior
            self.unlock_started = unlock_started
            self.closed = False
            self.executed: list[str] = []

        async def execute(self, sql: str, params=None):
            self.executed.append(sql)
            if "pg_advisory_unlock" in sql:
                if self.unlock_started is not None:
                    self.unlock_started.set()
                if self.unlock_behavior == "ok":
                    return _FakeCursor({"unlocked": True})
                if self.unlock_behavior == "false":
                    return _FakeCursor({"unlocked": False})
                if self.unlock_behavior == "error":
                    raise RuntimeError("broken pipe during unlock")
                if self.unlock_behavior == "hang":
                    await asyncio.Future()
            return _FakeCursor({"ok": True})

        async def close(self):
            self.closed = True

    class _FakePool:
        max_size = 4

        def __init__(self, conn: _FakeConn):
            self._conn = conn

        @asynccontextmanager
        async def connection(self, timeout=None):
            yield self._conn

    async def run():
        # 1. Normal release: unlocks cleanly without closing connection.
        c_ok = _FakeConn(unlock_behavior="ok")
        lock_ok = PostgresThreadLock(_FakePool(c_ok))
        async with lock_ok.acquire("t-1"):
            pass
        assert c_ok.closed is False
        assert any("pg_advisory_unlock" in q for q in c_ok.executed)

        # 2. Exception inside critical section: still unlocks cleanly without closing.
        c_exc = _FakeConn(unlock_behavior="ok")
        lock_exc = PostgresThreadLock(_FakePool(c_exc))
        with pytest.raises(ValueError, match="boom"):
            async with lock_exc.acquire("t-2"):
                raise ValueError("boom")
        assert c_exc.closed is False
        assert any("pg_advisory_unlock" in q for q in c_exc.executed)

        # 3. Unlock returns False: connection MUST be closed so pool discards it.
        c_false = _FakeConn(unlock_behavior="false")
        async with PostgresThreadLock(_FakePool(c_false)).acquire("t-3"):
            pass
        assert c_false.closed is True

        # 4. Unlock raises error: connection MUST be closed, no uncaught error from cleanup.
        c_err = _FakeConn(unlock_behavior="error")
        async with PostgresThreadLock(_FakePool(c_err)).acquire("t-4"):
            pass
        assert c_err.closed is True

        # 5. Unlock times out: connection MUST be closed cleanly.
        c_to = _FakeConn(unlock_behavior="hang")
        async with PostgresThreadLock(_FakePool(c_to), unlock_timeout=0.02).acquire("t-5"):
            pass
        assert c_to.closed is True

        # 6. Repeated cancellation during unlock: closes connection synchronously & propagates CancelledError.
        unlock_started = asyncio.Event()
        entered = asyncio.Event()
        c_cancel = _FakeConn(unlock_behavior="hang", unlock_started=unlock_started)
        lock_cancel = PostgresThreadLock(_FakePool(c_cancel), unlock_timeout=5.0)

        async def victim():
            async with lock_cancel.acquire("t-6"):
                entered.set()
                await asyncio.Future()

        task = asyncio.create_task(victim())
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        task.cancel()  # First cancel exits yield and starts hanging unlock.
        await asyncio.wait_for(unlock_started.wait(), timeout=1.0)
        task.cancel()  # Second cancel interrupts unlock directly (no asyncio.shield orphan).
        with pytest.raises(asyncio.CancelledError):
            await task
        assert c_cancel.closed is True

    asyncio.run(run())


# --- Real PostgreSQL 17 integration tests ---


@pytest.mark.postgres
def test_postgres_chat_threads_schema_upgrade_is_idempotent_and_preserves_legacy_rows(postgres_schema_url):
    """Legacy 3-column chat_threads rows survive setup() upgrades with safe metadata defaults."""

    async def run():
        async with database_resources(postgres_schema_url) as (pool, _store, _cp):
            # Simulate a pre-4.4.2 legacy chat_threads table with only 3 columns.
            async with pool.connection() as conn:
                await conn.execute(
                    """
                    CREATE TABLE chat_threads (
                        thread_id TEXT PRIMARY KEY,
                        owner_user_id TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                await conn.execute(
                    "INSERT INTO chat_threads (thread_id, owner_user_id) VALUES (%s, %s)",
                    ("legacy-thread-1", "farmer-legacy"),
                )

            auth_store = PostgresAuthStore(pool, _cipher())
            # Repeated setup() calls must be idempotent.
            await auth_store.setup()
            await auth_store.setup()

            legacy = await auth_store.get_thread(thread_id="legacy-thread-1", user_id="farmer-legacy")
            assert legacy is not None
            assert legacy.thread_id == "legacy-thread-1"
            assert legacy.owner_user_id == "farmer-legacy"
            assert legacy.title == DEFAULT_THREAD_TITLE
            assert legacy.turn_count == 0
            assert legacy.updated_at is not None
            assert legacy.last_message_at is None

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_thread_repository_crud_ordering_ownership_and_memory_preservation(postgres_schema_url):
    """Real PG 17: thread listing, newest-first ordering, ownership isolation, metadata updates, and memory safety."""

    async def run():
        async with database_resources(postgres_schema_url) as (pool, store, checkpointer):
            auth_store = PostgresAuthStore(pool, _cipher())
            await auth_store.setup()

            # Save long-term farmer memory for Alice to confirm thread deletion never touches it.
            await store.aput(("farmers", "farmer-alice"), "farm", {"field_id": "FIELD-001", "variety": "BG 352"})

            assert await auth_store.claim_or_verify_thread(thread_id="t-a1", user_id="farmer-alice") is True
            assert await auth_store.claim_or_verify_thread(thread_id="t-a2", user_id="farmer-alice") is True
            assert await auth_store.claim_or_verify_thread(thread_id="t-b1", user_id="farmer-bob") is True

            # Record turns; update t-a1 after t-a2 so t-a1 moves to the top of updated_at DESC.
            rec_a2 = await auth_store.record_thread_turn(
                thread_id="t-a2",
                user_id="farmer-alice",
                first_message="How much urea for BG 352?",
            )
            assert rec_a2 is not None
            assert rec_a2.title == "How much urea for BG 352?"
            assert rec_a2.turn_count == 1
            assert rec_a2.last_message_at is not None

            await asyncio.sleep(0.02)
            rec_a1 = await auth_store.record_thread_turn(
                thread_id="t-a1",
                user_id="farmer-alice",
                first_message="Check my Kurunegala paddy field",
            )
            assert rec_a1 is not None
            assert rec_a1.title == "Check my Kurunegala paddy field"
            assert rec_a1.turn_count == 1

            # Second turn on t-a1 preserves initial title and increments turn_count.
            rec_a1_t2 = await auth_store.record_thread_turn(
                thread_id="t-a1",
                user_id="farmer-alice",
                first_message="Follow-up question",
            )
            assert rec_a1_t2 is not None
            assert rec_a1_t2.title == "Check my Kurunegala paddy field"
            assert rec_a1_t2.turn_count == 2

            # Explicit title update works for owner, rejected for non-owner.
            assert (
                await auth_store.update_thread_title(thread_id="t-a1", user_id="farmer-bob", title="Hijacked")
                is None
            )
            renamed = await auth_store.update_thread_title(
                thread_id="t-a1",
                user_id="farmer-alice",
                title="Kurunegala Paddy Advisory",
            )
            assert renamed is not None
            assert renamed.title == "Kurunegala Paddy Advisory"

            # Listing is farmer-scoped and ordered newest updated first.
            alice_threads = await auth_store.list_threads(user_id="farmer-alice")
            assert [t.thread_id for t in alice_threads] == ["t-a1", "t-a2"]
            bob_threads = await auth_store.list_threads(user_id="farmer-bob")
            assert [t.thread_id for t in bob_threads] == ["t-b1"]

            # Cross-farmer ownership enforcement on get, record_turn, and delete.
            assert await auth_store.get_thread(thread_id="t-a1", user_id="farmer-bob") is None
            assert (
                await auth_store.record_thread_turn(thread_id="t-a1", user_id="farmer-bob", first_message="X")
                is None
            )
            assert await auth_store.delete_thread(thread_id="t-a1", user_id="farmer-bob") is False

            # Owner must tombstone the thread before metadata deletion.
            assert await auth_store.delete_thread(
                thread_id="t-a1",
                user_id="farmer-alice",
            ) is False

            assert await auth_store.mark_thread_deleting(
                thread_id="t-a1",
                user_id="farmer-alice",
            ) is True

            # Delete checkpoints and metadata; farmer memory remains intact.
            await checkpointer.adelete_thread("t-a1")
            assert await auth_store.delete_thread(
                thread_id="t-a1",
                user_id="farmer-alice",
            ) is True

            assert await auth_store.delete_thread(
                thread_id="t-a1",
                user_id="farmer-alice",
            ) is False
            assert [t.thread_id for t in await auth_store.list_threads(user_id="farmer-alice")] == ["t-a2"]

            alice_memory = await store.aget(("farmers", "farmer-alice"), "farm")
            assert alice_memory is not None
            assert alice_memory.value == {"field_id": "FIELD-001", "variety": "BG 352"}

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_thread_lock_serializes_across_pools_avoids_idle_in_tx_and_releases_on_cancel(postgres_schema_url):
    """Real PG 17: PostgresThreadLock coordinates across separate pools without holding open transactions."""

    async def run():
        async with (
            database_resources(postgres_schema_url, min_size=2, max_size=4) as (pool_a, _s1, _c1),
            database_resources(postgres_schema_url, min_size=2, max_size=4) as (pool_b, _s2, _c2),
        ):
            lock_a = PostgresThreadLock(pool_a, timeout=5.0)
            lock_b = PostgresThreadLock(pool_b, timeout=5.0)
            thread_id = "thread-cross-worker-1"

            acquired_a = asyncio.Event()
            release_a = asyncio.Event()
            acquired_b = asyncio.Event()
            events: list[str] = []

            async def holder_a():
                async with lock_a.acquire(thread_id):
                    events.append("a:acquired")
                    # Confirm no connection in this DB is held `idle in transaction` by the lock.
                    async with pool_a.connection() as check_conn:
                        cur = await check_conn.execute(
                            "SELECT count(*) AS n FROM pg_stat_activity "
                            "WHERE datname = current_database() AND state = 'idle in transaction'"
                        )
                        row = await cur.fetchone()
                        assert row is not None and row["n"] == 0
                    acquired_a.set()
                    await release_a.wait()
                    events.append("a:releasing")

            async def waiter_b():
                await acquired_a.wait()
                async with lock_b.acquire(thread_id):
                    events.append("b:acquired")
                    acquired_b.set()

            task_a = asyncio.create_task(holder_a())
            task_b = asyncio.create_task(waiter_b())
            await asyncio.wait_for(acquired_a.wait(), timeout=3.0)
            await asyncio.sleep(0.05)
            # Worker B must still be blocked while Worker A holds the advisory lock.
            assert not acquired_b.is_set()

            # Cancel Worker A while holding the lock; Worker B must acquire it cleanly afterwards.
            task_a.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_a

            await asyncio.wait_for(task_b, timeout=3.0)
            assert acquired_b.is_set()
            assert events == ["a:acquired", "b:acquired"]

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_nested_thread_and_farmer_locks_do_not_exhaust_small_pool(postgres_schema_url):
    """Real PG 17: shared PoolLockBudget prevents deadlocks when 6 concurrent ops nest thread -> farmer -> Store."""

    async def run():
        # Minimum combined pool size (3 = 1 thread lock + 1 farmer lock + 1 reserved query connection).
        async with database_resources(postgres_schema_url, min_size=1, max_size=3) as (pool, store, checkpointer):
            budget = PoolLockBudget(pool)
            assert budget.max_thread_locks == 1
            assert budget.max_farmer_locks == 1
            assert budget.reserved_query_connections == 1

            thread_lock = PostgresThreadLock(pool, lock_budget=budget, timeout=10.0)
            farmer_lock = PostgresFarmerLock(pool, lock_budget=budget, timeout=10.0)

            async def simulated_chat_turn(idx: int):
                tid = f"thread-nested-{idx}"
                uid = f"farmer-nested-{idx}"
                async with thread_lock.acquire(tid):
                    async with farmer_lock.acquire(uid):
                        await store.aput(("farmers", uid), "farm", {"field_id": f"FIELD-{idx}"})
                        saved = await store.aget(("farmers", uid), "farm")
                        assert saved is not None and saved.value["field_id"] == f"FIELD-{idx}"
                    cp = await checkpointer.aget_tuple({"configurable": {"thread_id": tid}})
                    assert cp is None

            await asyncio.wait_for(
                asyncio.gather(*(simulated_chat_turn(i) for i in range(6))),
                timeout=10.0,
            )

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_reconstruct_turns_from_real_async_postgres_saver_checkpoint(postgres_schema_url):
    """Real PG 17: reconstruct_turns_from_checkpoint parses real AsyncPostgresSaver checkpoints accurately."""

    async def run():
        thread_id = f"thread-real-cp-{uuid4().hex[:8]}"
        farmer_id = f"farmer-real-cp-{uuid4().hex[:8]}"
        async with database_resources(postgres_schema_url) as (pool, store, checkpointer):
            fieldsat = await load_fake_fieldsat()
            model = ScriptedChatModel(
                replies=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "save_requirements",
                                "args": {
                                    "field_id": "SL-PADDY-MINNERIYA",
                                    "crop": "rice",
                                    "problem": "leaf yellowing",
                                    "timeframe": "this week",
                                },
                                "id": "call-req-1",
                            }
                        ],
                    ),
                    AIMessage(content="I noted your Minneriya rice field and leaf yellowing."),
                    AIMessage(content="Apply split urea after checking standing water."),
                ]
            )
            orchestrator = build_orchestrator(
                model,
                fieldsat,
                build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
                build_advisory_agent(ScriptedChatModel(replies=[])),
                checkpointer=checkpointer,
                store=store,
                farmer_lock=PostgresFarmerLock(pool),
            )
            service = ChatService(orchestrator)
            await service.chat("My Minneriya rice field has leaf yellowing this week.", farmer_id, thread_id)
            await service.chat("What fertilizer should I apply?", farmer_id, thread_id)

            cp_tuple = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
            assert cp_tuple is not None

            turns = reconstruct_turns_from_checkpoint(cp_tuple)
            assert len(turns) == 2

            assert turns[0].message == "My Minneriya rice field has leaf yellowing this week."
            assert turns[0].answer == "I noted your Minneriya rice field and leaf yellowing."
            assert turns[0].tools_called == ["save_requirements"]
            assert turns[0].complete is True
            assert turns[0].requirements is None

            assert turns[1].message == "What fertilizer should I apply?"
            assert turns[1].answer == "Apply split urea after checking standing water."
            assert turns[1].tools_called == []
            assert turns[1].complete is True
            assert turns[1].requirements == {
                "field_id": "SL-PADDY-MINNERIYA",
                "crop": "rice",
                "problem": "leaf yellowing",
                "timeframe": "this week",
            }

    asyncio.run(run())
