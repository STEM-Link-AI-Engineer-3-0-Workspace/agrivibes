"""Phase 4.4.3.4.2: Offline and PostgreSQL 17 tests for /threads API and deletion tombstones."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.api.chat import router as chat_router
from agrivibe.api.threads import router as threads_router
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.pkce import hash_token
from agrivibe.auth.store import (
    AuthSession,
    AuthStoreError,
    ChatThreadRecord,
    DeletingThreadCandidate,
    PostgresAuthStore,
    ThreadDeletingError,
)
from agrivibe.config import Settings
from agrivibe.db.postgres import database_resources
from agrivibe.dependencies import get_chat_service, get_settings
from agrivibe.main import reconcile_abandoned_deleting_threads
from agrivibe.service.chatting import ChatService
from agrivibe.service.farmer_lock import PoolLockBudget, PostgresFarmerLock
from agrivibe.service.thread_lock import PerThreadAsyncLock, PostgresThreadLock
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat

_TEST_ENC_KEY = base64.urlsafe_b64encode(bytes(range(32))).decode("ascii")
_TRUSTED_ORIGIN = {"Origin": "http://localhost:7860"}


def _settings(*, auth_enabled: bool = True, db_url: str = "postgresql://agrivibe:pw@127.0.0.1:5432/agrivibe") -> Settings:
    if not auth_enabled:
        return Settings(
            _env_file=None,
            openai_api_key="test-key",
            pinecone_api_key="test-key",
            auth_enabled=False,
        )
    return Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        database_url=db_url,
        auth_enabled=True,
        cognito_region="ap-southeast-2",
        cognito_user_pool_id="ap-southeast-2_Threads1",
        cognito_client_id="threads-client",
        cognito_domain="https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com",
        cognito_redirect_uri="http://localhost:8000/auth/callback",
        auth_public_origin="http://localhost:8000",
        auth_frontend_url="http://localhost:7860",
        auth_cookie_secure=False,
        auth_cookie_same_site="lax",
        auth_session_max_age=3600,
        auth_transaction_ttl=600,
        auth_encryption_key_id="k1",
        auth_encryption_key=_TEST_ENC_KEY,
    )


class _FakeAuthStore:
    def __init__(self) -> None:
        self._sessions: dict[str, tuple[AuthSession, bool]] = {}
        self._threads: dict[str, tuple[ChatThreadRecord, datetime | None]] = {}
        self.list_error: Exception | None = None
        self.get_error: Exception | None = None
        self.mark_error: Exception | None = None
        self.delete_error: Exception | None = None

    def add_session(self, raw_token: str, *, user_id: str, expires_in_seconds: int = 3600, revoked: bool = False):
        now = datetime.now(UTC)
        sess = AuthSession(
            session_id=uuid4(),
            user_id=user_id,
            created_at=now - timedelta(minutes=1),
            expires_at=now + timedelta(seconds=expires_in_seconds),
        )
        self._sessions[hash_token(raw_token)] = (sess, revoked)
        return sess

    def add_thread(
        self,
        thread_id: str,
        *,
        user_id: str,
        title: str = "New conversation",
        turns: int = 1,
        updated_at: datetime | None = None,
        deleting_at: datetime | None = None,
    ) -> None:
        now = updated_at or datetime.now(UTC)
        rec = ChatThreadRecord(
            thread_id=thread_id,
            owner_user_id=user_id,
            title=title,
            turn_count=turns,
            created_at=now,
            updated_at=now,
            last_message_at=now,
        )
        self._threads[thread_id] = (rec, deleting_at)

    async def get_session(self, raw_token: str) -> AuthSession | None:
        entry = self._sessions.get(hash_token(raw_token))
        if entry is None:
            return None
        sess, revoked = entry
        if revoked or sess.expires_at <= datetime.now(UTC):
            return None
        return sess

    async def list_threads(self, *, user_id: str, limit: int = 50) -> list[ChatThreadRecord]:
        if self.list_error is not None:
            raise self.list_error
        active = [rec for rec, deleting_at in self._threads.values() if rec.owner_user_id == user_id and deleting_at is None]
        return sorted(active, key=lambda r: (r.updated_at, r.created_at), reverse=True)[:limit]

    async def get_thread(self, *, thread_id: str, user_id: str) -> ChatThreadRecord | None:
        if self.get_error is not None:
            raise self.get_error
        entry = self._threads.get(thread_id)
        if entry is None:
            return None
        rec, deleting_at = entry
        if rec.owner_user_id != user_id or deleting_at is not None:
            return None
        return rec

    async def mark_thread_deleting(self, *, thread_id: str, user_id: str) -> bool:
        if self.mark_error is not None:
            raise self.mark_error
        entry = self._threads.get(thread_id)
        if entry is None:
            return False
        rec, deleting_at = entry
        if rec.owner_user_id != user_id:
            return False
        self._threads[thread_id] = (rec, deleting_at or datetime.now(UTC))
        return True

    async def delete_thread(self, *, thread_id: str, user_id: str) -> bool:
        if self.delete_error is not None:
            raise self.delete_error
        entry = self._threads.get(thread_id)
        if entry is None:
            return False
        rec, deleting_at = entry
        if rec.owner_user_id != user_id or deleting_at is None:
            return False
        del self._threads[thread_id]
        return True

    async def claim_or_verify_thread(self, *, thread_id: str, user_id: str) -> bool:
        entry = self._threads.get(thread_id)
        if entry is None:
            self.add_thread(thread_id, user_id=user_id, turns=0)
            return True
        rec, deleting_at = entry
        if rec.owner_user_id != user_id:
            return False
        if deleting_at is not None:
            raise ThreadDeletingError("Conversation thread is being deleted.")
        return True


class _FakeCheckpointer:
    def __init__(self) -> None:
        self.checkpoints: dict[str, object] = {}
        self.deleted: list[str] = []
        self.get_error: Exception | None = None
        self.delete_error: Exception | None = None

    async def aget_tuple(self, config):
        if self.get_error is not None:
            raise self.get_error
        tid = config["configurable"]["thread_id"]
        return self.checkpoints.get(tid)

    async def adelete_thread(self, thread_id: str) -> None:
        if self.delete_error is not None:
            raise self.delete_error
        self.deleted.append(thread_id)
        self.checkpoints.pop(thread_id, None)


def _build_app(
    *,
    auth_enabled: bool = True,
    auth_store: object | None = None,
    checkpointer: object | None = None,
    thread_lock: object | None = None,
    chat_service: object | None = None,
    db_url: str = "postgresql://agrivibe:pw@127.0.0.1:5432/agrivibe",
) -> FastAPI:
    app = FastAPI()
    app.include_router(threads_router)
    app.include_router(chat_router)
    app.state.auth_store = auth_store
    app.state.checkpointer = checkpointer
    app.state.thread_lock = thread_lock
    app.state.chat_service = chat_service
    app.dependency_overrides[get_settings] = lambda: _settings(auth_enabled=auth_enabled, db_url=db_url)
    if chat_service is not None:
        app.dependency_overrides[get_chat_service] = lambda: chat_service
    return app


# --- Offline API & Security Tests ---


def test_threads_endpoints_require_auth_and_return_503_when_auth_disabled():
    auth_store = _FakeAuthStore()
    auth_store.add_session("expired", user_id="sub-a", expires_in_seconds=-5)
    auth_store.add_session("revoked", user_id="sub-a", revoked=True)

    app_on = _build_app(auth_enabled=True, auth_store=auth_store, checkpointer=_FakeCheckpointer())
    for client in (
        TestClient(app_on),
        TestClient(app_on, cookies={"agrivibe_session": "unknown"}),
        TestClient(app_on, cookies={"agrivibe_session": "expired"}),
        TestClient(app_on, cookies={"agrivibe_session": "revoked"}),
    ):
        assert client.get("/threads").status_code == 401
        assert client.get("/threads/t-1").status_code == 401
        assert client.delete("/threads/t-1", headers=_TRUSTED_ORIGIN).status_code == 401

    app_off = _build_app(auth_enabled=False, auth_store=auth_store)
    auth_store.add_session("valid", user_id="sub-a")
    c_off = TestClient(app_off, cookies={"agrivibe_session": "valid"})
    assert c_off.get("/threads").status_code == 503
    assert c_off.get("/threads/t-1").status_code == 503
    assert c_off.delete("/threads/t-1", headers=_TRUSTED_ORIGIN).status_code == 503


def test_threads_list_detail_filtering_ownership_404_and_cache_control():
    auth_store = _FakeAuthStore()
    auth_store.add_session("tok-alice", user_id="sub-alice")
    auth_store.add_session("tok-bob", user_id="sub-bob")

    t_old = datetime.now(UTC) - timedelta(hours=2)
    t_new = datetime.now(UTC) - timedelta(minutes=5)
    auth_store.add_thread("t-old", user_id="sub-alice", title="Older question", turns=1, updated_at=t_old)
    auth_store.add_thread("t-new", user_id="sub-alice", title="Newer question", turns=2, updated_at=t_new)
    auth_store.add_thread("t-del", user_id="sub-alice", title="Deleting thread", turns=1, deleting_at=t_new)
    auth_store.add_thread("t-bob", user_id="sub-bob", title="Bob private thread", turns=1, updated_at=t_new)

    cp = _FakeCheckpointer()
    cp.checkpoints["t-new"] = SimpleNamespace(
        checkpoint={
            "channel_values": {
                "messages": [
                    SystemMessage(content="INTERNAL SYSTEM PROMPT"),
                    HumanMessage(content="Question 1"),
                    AIMessage(content="", tool_calls=[{"name": "save_requirements", "args": {}, "id": "c1"}]),
                    ToolMessage(content="INTERNAL SAVE REQ OUTPUT", tool_call_id="c1", name="save_requirements"),
                    AIMessage(content="Answer 1"),
                    HumanMessage(content="Question 2"),
                    AIMessage(content="", tool_calls=[{"name": "ask_advisory_agent", "args": {}, "id": "c2"}]),
                    ToolMessage(content="Advisory Answer 2", tool_call_id="c2", name="ask_advisory_agent"),
                    # Trailing interrupted turn with non-return-direct tool output -> must be excluded from history.
                    HumanMessage(content="Interrupted Q3"),
                    AIMessage(content="", tool_calls=[{"name": "list_fields", "args": {}, "id": "c3"}]),
                    ToolMessage(content="RAW_INTERNAL_LIST_FIELDS", tool_call_id="c3", name="list_fields"),
                ],
                "requirements": {"field_id": "FIELD-001", "crop": "rice"},
                "findings": {
                    "weather": {"summary": "Dry", "data": {"rain_mm": 0}},
                    "malformed": "not-a-dict",
                },
            }
        }
    )

    app = _build_app(auth_enabled=True, auth_store=auth_store, checkpointer=cp, thread_lock=PerThreadAsyncLock())
    alice = TestClient(app, cookies={"agrivibe_session": "tok-alice"})
    bob = TestClient(app, cookies={"agrivibe_session": "tok-bob"})

    # 1. GET /threads: newest first, excludes tombstones and other farmers' threads.
    res_list = alice.get("/threads")
    assert res_list.status_code == 200
    assert res_list.headers.get("cache-control") == "no-store"
    items = res_list.json()
    assert [i["thread_id"] for i in items] == ["t-new", "t-old"]
    assert set(items[0].keys()) == {"thread_id", "title", "updated_at", "turns"}

    # 2. Empty thread list for farmer with no active threads.
    auth_store.add_session("tok-empty", user_id="sub-empty")
    res_empty = TestClient(app, cookies={"agrivibe_session": "tok-empty"}).get("/threads")
    assert res_empty.status_code == 200
    assert res_empty.json() == []
    assert res_empty.headers.get("cache-control") == "no-store"

    # 3. GET /threads/{thread_id}: chronological completed turns only, no system/internal tool leaks.
    res_detail = alice.get("/threads/t-new")
    assert res_detail.status_code == 200
    assert res_detail.headers.get("cache-control") == "no-store"
    body = res_detail.json()
    assert body["thread_id"] == "t-new"
    assert body["title"] == "Newer question"
    assert body["turns"] == 2
    assert len(body["history"]) == 2
    assert body["history"][0]["message"] == "Question 1"
    assert body["history"][0]["answer"] == "Answer 1"
    assert body["history"][0]["tools_called"] == ["save_requirements"]
    assert body["history"][1]["message"] == "Question 2"
    assert body["history"][1]["answer"] == "Advisory Answer 2"
    assert "INTERNAL SYSTEM PROMPT" not in res_detail.text
    assert "RAW_INTERNAL_LIST_FIELDS" not in res_detail.text
    assert "Interrupted Q3" not in res_detail.text

    # 4. Identical 404 for nonexistent, foreign-owned, and deleting threads.
    r_missing = alice.get("/threads/does-not-exist")
    r_foreign = bob.get("/threads/t-new")
    r_deleting = alice.get("/threads/t-del")
    assert r_missing.status_code == r_foreign.status_code == r_deleting.status_code == 404
    assert r_missing.json() == r_foreign.json() == r_deleting.json() == {"detail": "Conversation not found."}


def test_delete_thread_enforces_csrf_origin_404_and_sanitized_errors():
    auth_store = _FakeAuthStore()
    auth_store.add_session("tok-alice", user_id="sub-alice")
    auth_store.add_session("tok-bob", user_id="sub-bob")
    auth_store.add_thread("t-1", user_id="sub-alice", title="Alice thread", turns=1)

    cp = _FakeCheckpointer()
    app = _build_app(auth_enabled=True, auth_store=auth_store, checkpointer=cp, thread_lock=PerThreadAsyncLock())
    alice = TestClient(app, cookies={"agrivibe_session": "tok-alice"})
    bob = TestClient(app, cookies={"agrivibe_session": "tok-bob"})

    # Missing Origin/Referer -> 403.
    assert alice.delete("/threads/t-1").status_code == 403
    # Untrusted Origin -> 403.
    assert alice.delete("/threads/t-1", headers={"Origin": "https://evil.example.com"}).status_code == 403
    # Foreign-owned & nonexistent -> identical 404.
    r_foreign = bob.delete("/threads/t-1", headers=_TRUSTED_ORIGIN)
    r_missing = alice.delete("/threads/nonexistent", headers=_TRUSTED_ORIGIN)
    assert r_foreign.status_code == r_missing.status_code == 404
    assert r_foreign.json() == r_missing.json()

    # Successful deletion -> 204 + Cache-Control: no-store.
    r_ok = alice.delete("/threads/t-1", headers=_TRUSTED_ORIGIN)
    assert r_ok.status_code == 204
    assert r_ok.headers.get("cache-control") == "no-store"
    assert "t-1" in cp.deleted

    # Sanitized 503 on database error.
    auth_store.list_error = AuthStoreError("db failure secret-pw")
    r_err = alice.get("/threads")
    assert r_err.status_code == 503
    assert "secret-pw" not in r_err.text


def test_chat_rejects_tombstoned_thread_with_409_without_calling_service():
    class _ForbiddenChatService:
        def __init__(self) -> None:
            self.called = False

        async def chat(self, *args, **kwargs):
            self.called = True
            raise AssertionError("service.chat must not be called for tombstoned thread")

    auth_store = _FakeAuthStore()
    auth_store.add_session("tok-a", user_id="sub-a")
    auth_store.add_thread("t-tomb", user_id="sub-a", deleting_at=datetime.now(UTC))
    svc = _ForbiddenChatService()
    app = _build_app(auth_enabled=True, auth_store=auth_store, chat_service=svc, thread_lock=PerThreadAsyncLock())

    res = TestClient(app, cookies={"agrivibe_session": "tok-a"}).post(
        "/chat", json={"message": "Resurrect me", "thread_id": "t-tomb"}
    )
    assert res.status_code == 409
    assert svc.called is False


def test_background_reconciliation_skips_locked_and_revalidates_stale_candidates():
    """Post-lock revalidation prevents a stale candidate from deleting a reused active thread."""

    class _BusyLock:
        @asynccontextmanager
        async def acquire(self, thread_id: str):
            if thread_id == "t-locked":
                raise TimeoutError("busy")
            yield

    class _StaleRevalidationStore:
        def __init__(self) -> None:
            self.revalidated: list[str] = []
            self.deleted: list[str] = []

        async def list_abandoned_deleting_threads(self, *, min_age_seconds: int = 60, limit: int = 50):
            old = datetime.now(UTC) - timedelta(minutes=10)
            return [
                DeletingThreadCandidate("t-locked", "sub-a", old),
                DeletingThreadCandidate("t-stale-reused", "sub-a", old),
                DeletingThreadCandidate("t-valid", "sub-a", old),
            ]

        async def revalidate_deleting_thread(self, *, thread_id: str, user_id: str, min_age_seconds: int) -> bool:
            self.revalidated.append(thread_id)
            return thread_id == "t-valid"

        async def delete_thread(self, *, thread_id: str, user_id: str) -> bool:
            self.deleted.append(thread_id)
            return True

    cp = _FakeCheckpointer()
    cp.checkpoints["t-stale-reused"] = "ACTIVE_NEW_CHECKPOINT"
    cp.checkpoints["t-valid"] = "ABANDONED_CHECKPOINT"
    store = _StaleRevalidationStore()

    reconciled = asyncio.run(
        reconcile_abandoned_deleting_threads(
            store,  # type: ignore[arg-type]
            checkpointer=cp,
            thread_lock=_BusyLock(),
            min_age_seconds=60,
            limit=50,
        )
    )
    assert reconciled == 1
    assert store.revalidated == ["t-stale-reused", "t-valid"]
    assert cp.deleted == ["t-valid"]
    assert store.deleted == ["t-valid"]
    # The newly active thread with the same ID must remain completely untouched.
    assert cp.checkpoints["t-stale-reused"] == "ACTIVE_NEW_CHECKPOINT"


# --- Real PostgreSQL 17 Integration & Recovery Tests ---


@pytest.mark.postgres
def test_postgres_tombstone_migration_revalidation_and_deletion_recovery(postgres_schema_url):
    """Real PG 17: legacy migration, tombstone semantics, partial failures, restart persistence, retry, and memory safety."""

    async def run():
        suffix = uuid4().hex[:8]
        farmer_a = f"cognito-sub-rec-a-{suffix}"
        farmer_b = f"cognito-sub-rec-b-{suffix}"
        thread_1 = f"thread-rec-1-{suffix}"
        thread_2 = f"thread-rec-2-{suffix}"
        cipher = AuthSecretCipher(active_key_id="k1", active_key=bytes(range(32)))

        # Phase A: Legacy table without deleting_at migrates cleanly with deleting_at IS NULL.
        async with database_resources(postgres_schema_url, min_size=2, max_size=6) as (pool, store, checkpointer):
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
                    ("legacy-active-1", farmer_a),
                )

            auth_store = PostgresAuthStore(pool, cipher)
            await auth_store.setup()
            await auth_store.setup()

            legacy = await auth_store.get_thread(thread_id="legacy-active-1", user_id=farmer_a)
            assert legacy is not None
            # delete_thread must refuse to delete an active (non-tombstoned) thread.
            assert await auth_store.delete_thread(thread_id="legacy-active-1", user_id=farmer_a) is False

            # Persist farmer memory to verify deletion NEVER touches AsyncPostgresStore.
            await store.aput(("farmers", farmer_a), "farm", {"field_id": "FIELD-001", "variety": "BG 352"})

            sess_a = await auth_store.create_session(user_id=farmer_a, max_age_seconds=3600)
            sess_b = await auth_store.create_session(user_id=farmer_b, max_age_seconds=3600)

            budget = PoolLockBudget(pool)
            farmer_lock = PostgresFarmerLock(pool, lock_budget=budget)
            thread_lock = PostgresThreadLock(pool, lock_budget=budget)
            fieldsat = await load_fake_fieldsat()
            model = ScriptedChatModel(
                replies=[
                    AIMessage(content="Answer for thread 1."),
                    AIMessage(content="Answer for thread 2."),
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
                farmer_lock=farmer_lock,
            )
            app = _build_app(
                auth_enabled=True,
                auth_store=auth_store,
                checkpointer=checkpointer,
                thread_lock=thread_lock,
                chat_service=ChatService(orchestrator),
                db_url=postgres_schema_url,
            )

            async with (
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://localhost:8000",
                    cookies={"agrivibe_session": sess_a.raw_token},
                ) as client_a,
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://localhost:8000",
                    cookies={"agrivibe_session": sess_b.raw_token},
                ) as client_b,
            ):
                assert (await client_a.post("/chat", json={"message": "First thread", "thread_id": thread_1})).status_code == 200
                assert (await client_a.post("/chat", json={"message": "Second thread", "thread_id": thread_2})).status_code == 200

                # Failure 1: Checkpoint deletion fails -> 503, tombstone persists, repeated marking preserves deleting_at.
                orig_adelete = checkpointer.adelete_thread

                async def fail_cp_delete(tid: str) -> None:
                    raise psycopg.OperationalError("simulated checkpoint delete outage")

                checkpointer.adelete_thread = fail_cp_delete  # type: ignore[method-assign]
                r_fail_cp = await client_a.delete(f"/threads/{thread_1}", headers=_TRUSTED_ORIGIN)
                assert r_fail_cp.status_code == 503
                checkpointer.adelete_thread = orig_adelete  # type: ignore[method-assign]

                async with pool.connection() as conn:
                    row1 = await (await conn.execute("SELECT deleting_at FROM chat_threads WHERE thread_id = %s", (thread_1,))).fetchone()
                assert row1 is not None and row1["deleting_at"] is not None
                first_deleting_at = row1["deleting_at"]

                # Repeated mark_thread_deleting preserves original deleting_at.
                assert await auth_store.mark_thread_deleting(thread_id=thread_1, user_id=farmer_a) is True
                async with pool.connection() as conn:
                    row2 = await (await conn.execute("SELECT deleting_at FROM chat_threads WHERE thread_id = %s", (thread_1,))).fetchone()
                assert row2 is not None and row2["deleting_at"] == first_deleting_at

                # Tombstoned thread is hidden from GET /threads and GET /threads/{id}, and blocked from POST /chat (409).
                listed = (await client_a.get("/threads")).json()
                assert thread_1 not in [t["thread_id"] for t in listed]
                assert (await client_a.get(f"/threads/{thread_1}")).status_code == 404
                assert (await client_a.post("/chat", json={"message": "Try reuse", "thread_id": thread_1})).status_code == 409
                # Foreign farmer still gets 404 on DELETE.
                assert (await client_b.delete(f"/threads/{thread_1}", headers=_TRUSTED_ORIGIN)).status_code == 404

                # Failure 2: Checkpoint deletion succeeds, metadata row delete fails -> 503, tombstone stays.
                orig_meta_delete = auth_store.delete_thread

                async def fail_meta_delete(**kwargs) -> bool:
                    raise AuthStoreError("simulated metadata delete outage")

                auth_store.delete_thread = fail_meta_delete  # type: ignore[method-assign]
                r_fail_meta = await client_a.delete(f"/threads/{thread_2}", headers=_TRUSTED_ORIGIN)
                assert r_fail_meta.status_code == 503
                auth_store.delete_thread = orig_meta_delete  # type: ignore[method-assign]
                assert await checkpointer.aget_tuple({"configurable": {"thread_id": thread_2}}) is None

        # Phase B: Recreate PostgreSQL pool (simulating server restart).
        # Tombstones survive restart, POST /chat still cannot resurrect, DELETE retry & background sweep finish cleanly.
        async with database_resources(postgres_schema_url, min_size=2, max_size=6) as (pool_2, store_2, cp_2):
            auth_2 = PostgresAuthStore(pool_2, cipher)
            budget_2 = PoolLockBudget(pool_2)
            lock_2 = PostgresThreadLock(pool_2, lock_budget=budget_2)
            app_2 = _build_app(
                auth_enabled=True,
                auth_store=auth_2,
                checkpointer=cp_2,
                thread_lock=lock_2,
                db_url=postgres_schema_url,
            )

            # Revalidation checks age, owner, and existence accurately.
            assert await auth_2.revalidate_deleting_thread(thread_id=thread_1, user_id=farmer_a, min_age_seconds=0) is True
            assert await auth_2.revalidate_deleting_thread(thread_id=thread_1, user_id=farmer_b, min_age_seconds=0) is False
            assert await auth_2.revalidate_deleting_thread(thread_id=thread_1, user_id=farmer_a, min_age_seconds=3600) is False
            assert await auth_2.revalidate_deleting_thread(thread_id="legacy-active-1", user_id=farmer_a, min_age_seconds=0) is False

            # Owner retries DELETE on thread_1 after restart -> completes with 204.
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_2),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess_a.raw_token},
            ) as client_a2:
                r_retry = await client_a2.delete(f"/threads/{thread_1}", headers=_TRUSTED_ORIGIN)
                assert r_retry.status_code == 204
                assert await cp_2.aget_tuple({"configurable": {"thread_id": thread_1}}) is None

            # Background sweep finalizes abandoned thread_2 (min_age_seconds=0 for deterministic test).
            swept = await reconcile_abandoned_deleting_threads(
                auth_2,
                checkpointer=cp_2,
                thread_lock=lock_2,
                min_age_seconds=0,
                limit=50,
            )
            assert swept == 1
            assert await auth_2.list_abandoned_deleting_threads(min_age_seconds=0, limit=50) == []

            # Farmer memory in AsyncPostgresStore MUST remain completely untouched.
            mem = await store_2.aget(("farmers", farmer_a), "farm")
            assert mem is not None
            assert mem.value == {"field_id": "FIELD-001", "variety": "BG 352"}

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_concurrent_chat_and_delete_and_double_delete_are_serialized(postgres_schema_url):
    """Real PG 17: active chat completes before DELETE, and concurrent DELETEs return [204, 404]."""

    async def run():
        suffix = uuid4().hex[:8]
        farmer_id = f"cognito-sub-conc-{suffix}"
        thread_chat_del = f"thread-cd-{suffix}"
        thread_double_del = f"thread-dd-{suffix}"
        cipher = AuthSecretCipher(active_key_id="k1", active_key=bytes(range(32)))

        chat_entered = asyncio.Event()
        release_chat = asyncio.Event()

        async with database_resources(postgres_schema_url, min_size=2, max_size=6) as (pool, store, checkpointer):
            auth_store = PostgresAuthStore(pool, cipher)
            await auth_store.setup()
            sess = await auth_store.create_session(user_id=farmer_id, max_age_seconds=3600)

            budget = PoolLockBudget(pool)
            farmer_lock = PostgresFarmerLock(pool, lock_budget=budget)
            thread_lock = PostgresThreadLock(pool, lock_budget=budget)

            fieldsat = await load_fake_fieldsat()
            model = ScriptedChatModel(replies=[AIMessage(content="Reply 1."), AIMessage(content="Reply 2.")])
            orchestrator = build_orchestrator(
                model,
                fieldsat,
                build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
                build_advisory_agent(ScriptedChatModel(replies=[])),
                checkpointer=checkpointer,
                store=store,
                farmer_lock=farmer_lock,
            )
            real_svc = ChatService(orchestrator)

            class _GatedChatService:
                orchestrator = real_svc.orchestrator

                async def chat(self, message, user_id, thread_id=None, *, enforce_thread_ownership=False):
                    if thread_id == thread_chat_del:
                        chat_entered.set()
                        await asyncio.wait_for(release_chat.wait(), timeout=3.0)
                    return await real_svc.chat(
                        message, user_id, thread_id, enforce_thread_ownership=enforce_thread_ownership
                    )

            app = _build_app(
                auth_enabled=True,
                auth_store=auth_store,
                checkpointer=checkpointer,
                thread_lock=thread_lock,
                chat_service=_GatedChatService(),
                db_url=postgres_schema_url,
            )

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess.raw_token},
            ) as client:
                # 1. Start chat on thread_chat_del; while chat holds thread_lock, launch DELETE.
                chat_task = asyncio.create_task(
                    client.post("/chat", json={"message": "Active turn", "thread_id": thread_chat_del})
                )
                await asyncio.wait_for(chat_entered.wait(), timeout=3.0)
                del_task = asyncio.create_task(
                    client.delete(f"/threads/{thread_chat_del}", headers=_TRUSTED_ORIGIN)
                )
                await asyncio.sleep(0.05)
                assert not del_task.done()

                release_chat.set()
                r_chat, r_del = await asyncio.gather(chat_task, del_task)
                assert r_chat.status_code == 200
                assert r_del.status_code == 204
                assert await checkpointer.aget_tuple({"configurable": {"thread_id": thread_chat_del}}) is None

                # 2. Seed thread_double_del, then issue two concurrent DELETE requests -> [204, 404].
                assert (
                    await client.post("/chat", json={"message": "To delete twice", "thread_id": thread_double_del})
                ).status_code == 200
                d1, d2 = await asyncio.gather(
                    client.delete(f"/threads/{thread_double_del}", headers=_TRUSTED_ORIGIN),
                    client.delete(f"/threads/{thread_double_del}", headers=_TRUSTED_ORIGIN),
                )
                assert sorted([d1.status_code, d2.status_code]) == [204, 404]

    asyncio.run(run())
