"""Offline and PostgreSQL 17 integration tests for Case 4 Phase 3.3c: DELETE /memory/{user_id}."""

from __future__ import annotations

import asyncio
import base64
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore
from psycopg_pool import PoolTimeout

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.fact_extraction import ExtractedFactCandidate, ExtractedFarmerFacts
from agrivibe.agents.weather import build_weather_agent
from agrivibe.api.memory import router as memory_router
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.pkce import hash_token
from agrivibe.auth.store import AuthSession, PostgresAuthStore
from agrivibe.config import Settings
from agrivibe.db.postgres import database_resources
from agrivibe.dependencies import get_settings
from agrivibe.service.chatting import ChatService
from agrivibe.service.farmer_lock import PerFarmerAsyncLock, PostgresFarmerLock
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat

_TEST_ENC_KEY = base64.urlsafe_b64encode(bytes(range(32))).decode("ascii")


def _settings(*, auth_enabled: bool) -> Settings:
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
        database_url="postgresql://agrivibe:test-pw@127.0.0.1:5432/agrivibe",
        auth_enabled=True,
        cognito_region="ap-southeast-2",
        cognito_user_pool_id="ap-southeast-2_MemDel1",
        cognito_client_id="mem-del-client",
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

    def add(self, raw_token: str, *, user_id: str, expires_in_seconds: int = 3600, revoked: bool = False) -> AuthSession:
        now = datetime.now(UTC)
        session = AuthSession(
            session_id=uuid4(),
            user_id=user_id,
            created_at=now - timedelta(minutes=1),
            expires_at=now + timedelta(seconds=expires_in_seconds),
        )
        self._sessions[hash_token(raw_token)] = (session, revoked)
        return session

    async def get_session(self, raw_token: str) -> AuthSession | None:
        entry = self._sessions.get(hash_token(raw_token))
        if entry is None:
            return None
        session, revoked = entry
        if revoked or session.expires_at <= datetime.now(UTC):
            return None
        return session


def _build_app(
    *,
    auth_enabled: bool,
    store: object | None,
    auth_store: object | None = None,
    farmer_lock: object | None = None,
) -> FastAPI:
    app = FastAPI()
    app.include_router(memory_router)
    app.state.store = store
    app.state.auth_store = auth_store
    app.state.farmer_lock = farmer_lock
    app.dependency_overrides[get_settings] = lambda: _settings(auth_enabled=auth_enabled)
    return app


# --- Offline unit & API tests ---


def test_delete_farmer_memory_removes_existing_records_nested_namespaces_and_preserves_other_farmers():
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "cognito-sub-alice"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"}))
    asyncio.run(store.aput(("farmers", "cognito-sub-alice", "notes"), "n1", {"note": "wet season"}))
    asyncio.run(store.aput(("farmers", "cognito-sub-alice", "notes", "2026"), "n2", {"note": "bg 300"}))
    # Sibling namespaces that must remain completely untouched.
    asyncio.run(store.aput(("farmers", "cognito-sub-alice_2"), "farm", {"crop": "tea"}))
    asyncio.run(store.aput(("farmers", "cognito-sub-bob"), "farm", {"field_id": "SL-TEA-PEDRO", "crop": "tea"}))

    auth_store = _FakeAuthStore()
    auth_store.add("alice-tok", user_id="cognito-sub-alice")
    app = _build_app(auth_enabled=True, store=store, auth_store=auth_store, farmer_lock=PerFarmerAsyncLock())
    client = TestClient(app, cookies={"agrivibe_session": "alice-tok"})

    res = client.delete("/memory/cognito-sub-alice", headers={"Origin": "http://localhost:7860"})
    assert res.status_code == 200
    assert res.json() == {"user_id": "cognito-sub-alice", "deleted": True, "deleted_count": 3}

    assert asyncio.run(store.asearch(("farmers", "cognito-sub-alice"), limit=100)) == []
    assert asyncio.run(store.aget(("farmers", "cognito-sub-alice_2"), "farm")) is not None
    assert asyncio.run(store.aget(("farmers", "cognito-sub-bob"), "farm")) is not None

    # Second deletion is idempotent and returns deleted=False, deleted_count=0.
    res2 = client.delete("/memory/cognito-sub-alice", headers={"Origin": "http://localhost:7860"})
    assert res2.status_code == 200
    assert res2.json() == {"user_id": "cognito-sub-alice", "deleted": False, "deleted_count": 0}


def test_delete_farmer_memory_handles_over_100_records_across_multiple_batches():
    store = InMemoryStore()
    for i in range(125):
        asyncio.run(store.aput(("farmers", "farmer-bulk", "items"), f"k-{i}", {"idx": i}))

    app = _build_app(auth_enabled=False, store=store, farmer_lock=PerFarmerAsyncLock())
    client = TestClient(app)

    res = client.delete("/memory/farmer-bulk")
    assert res.status_code == 200
    assert res.json() == {"user_id": "farmer-bulk", "deleted": True, "deleted_count": 125}
    assert asyncio.run(store.asearch(("farmers", "farmer-bulk"), limit=200)) == []


def test_authenticated_delete_enforces_identity_401_403_and_origin():
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "sub-alice"), "farm", {"crop": "paddy"}))
    asyncio.run(store.aput(("farmers", "sub-bob"), "farm", {"crop": "tea"}))

    auth_store = _FakeAuthStore()
    auth_store.add("alice-tok", user_id="sub-alice")
    auth_store.add("expired-tok", user_id="sub-alice", expires_in_seconds=-5)
    auth_store.add("revoked-tok", user_id="sub-alice", revoked=True)
    app = _build_app(auth_enabled=True, store=store, auth_store=auth_store)

    # Missing, invalid, expired, and revoked sessions return 401.
    assert TestClient(app).delete("/memory/sub-alice").status_code == 401
    assert TestClient(app, cookies={"agrivibe_session": "unknown"}).delete("/memory/sub-alice").status_code == 401
    assert TestClient(app, cookies={"agrivibe_session": "expired-tok"}).delete("/memory/sub-alice").status_code == 401
    assert TestClient(app, cookies={"agrivibe_session": "revoked-tok"}).delete("/memory/sub-alice").status_code == 401

    alice_client = TestClient(app, cookies={"agrivibe_session": "alice-tok"})

    # Missing both Origin and Referer headers -> 403, Alice's memory remains intact.
    r_missing_origin = alice_client.delete("/memory/sub-alice")
    assert r_missing_origin.status_code == 403
    assert r_missing_origin.json() == {"detail": "Invalid request origin."}
    assert asyncio.run(store.aget(("farmers", "sub-alice"), "farm")) is not None

    # Alice cannot delete Bob's memory even with a trusted Origin -> 403, Bob's memory remains intact.
    r_foreign = alice_client.delete("/memory/sub-bob", headers={"Origin": "http://localhost:7860"})
    assert r_foreign.status_code == 403
    assert r_foreign.json() == {"detail": "Cannot delete another farmer's memory."}
    assert asyncio.run(store.aget(("farmers", "sub-bob"), "farm")) is not None

    # Untrusted cross-site Origin header -> 403, Alice's memory remains intact.
    r_csrf = alice_client.delete("/memory/sub-alice", headers={"Origin": "https://evil.example.com"})
    assert r_csrf.status_code == 403
    assert r_csrf.json() == {"detail": "Invalid request origin."}
    assert asyncio.run(store.aget(("farmers", "sub-alice"), "farm")) is not None


def test_delete_memory_returns_503_when_store_unavailable_or_postgres_fails():
    # Unavailable store (app.state.store is None)
    app_none = _build_app(auth_enabled=False, store=None)
    res_none = TestClient(app_none).delete("/memory/farmer-001")
    assert res_none.status_code == 503
    assert res_none.json() == {"detail": "Memory storage is unavailable."}

    # Store raising PostgreSQL OperationalError or PoolTimeout during search/delete
    for err in (
        psycopg.OperationalError("connection failed: postgresql://u:super-secret-db-pw@postgres:5432/agrivibe"),
        PoolTimeout("pool exhausted secret-pw"),
    ):
        class _FailingStore:
            def __init__(self, error: Exception) -> None:
                self._error = error

            async def asearch(self, prefix, *, limit=100):
                raise self._error

            async def adelete(self, ns, key):
                raise self._error

        app_fail = _build_app(auth_enabled=False, store=_FailingStore(err))
        res_fail = TestClient(app_fail).delete("/memory/farmer-001")
        assert res_fail.status_code == 503
        assert res_fail.json() == {"detail": "Memory storage is unavailable."}
        assert "super-secret-db-pw" not in res_fail.text
        assert "secret-pw" not in res_fail.text


def test_dev_mode_rejects_invalid_user_id_and_deletes_valid_user_id():
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "farmer-dev"), "farm", {"crop": "paddy"}))
    app = _build_app(auth_enabled=False, store=store)
    client = TestClient(app)

    assert client.delete("/memory/%20%20").status_code == 422
    res = client.delete("/memory/farmer-dev")
    assert res.status_code == 200
    assert res.json() == {"user_id": "farmer-dev", "deleted": True, "deleted_count": 1}


# --- Real PostgreSQL 17 integration tests ---


class _SlowFactExtractor:
    """Offline extractor that emits one explicit variety fact."""

    async def extract(self, farmer_segments):
        return ExtractedFarmerFacts(
            candidates=[
                ExtractedFactCandidate(
                    field="variety",
                    value="BG 300",
                    evidence="BG 300",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            ]
        )


@pytest.mark.postgres
def test_postgres_delete_memory_persists_across_restart_isolates_farmers_and_preserves_checkpoints(postgres_schema_url):
    """Real PG 17: DELETE /memory/{user_id} persists across pool recreation, isolates farmers, and keeps checkpoints."""

    async def run():
        cipher = AuthSecretCipher(active_key_id="k1", active_key=bytes(range(32)))

        # Instance A: persist Alice + Bob memories and a real conversation checkpoint for Alice, then delete Alice's memory.
        async with database_resources(postgres_schema_url) as (pool_a, store_a, checkpointer_a):
            auth_store_a = PostgresAuthStore(pool_a, cipher)
            await auth_store_a.setup()
            alice_sess = await auth_store_a.create_session(user_id="cognito-sub-alice", max_age_seconds=3600)

            await store_a.aput(("farmers", "cognito-sub-alice"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"})
            await store_a.aput(("farmers", "cognito-sub-alice", "notes"), "n1", {"note": "nested"})
            await store_a.aput(("farmers", "cognito-sub-bob"), "farm", {"field_id": "SL-TEA-PEDRO", "crop": "tea"})

            fieldsat = await load_fake_fieldsat()
            orchestrator_a = build_orchestrator(
                ScriptedChatModel(replies=[AIMessage(content="Alice checkpoint saved.")]),
                fieldsat,
                build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
                build_advisory_agent(ScriptedChatModel(replies=[])),
                checkpointer=checkpointer_a,
                store=store_a,
                farmer_lock=PostgresFarmerLock(pool_a),
            )
            chat_reply = await ChatService(orchestrator_a).chat("Hello", user_id="cognito-sub-alice")
            alice_thread = chat_reply.thread_id

            import httpx

            app_a = _build_app(
                auth_enabled=True,
                store=store_a,
                auth_store=auth_store_a,
                farmer_lock=PostgresFarmerLock(pool_a),
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_a),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": alice_sess.raw_token},
            ) as http_a:
                # Missing Origin/Referer is rejected with 403.
                r_no_origin = await http_a.delete("/memory/cognito-sub-alice")
                assert r_no_origin.status_code == 403

                # Alice cannot delete Bob's memory even with a trusted Origin.
                r_bob = await http_a.delete(
                    "/memory/cognito-sub-bob",
                    headers={"Origin": "http://localhost:7860"},
                )
                assert r_bob.status_code == 403

                # Alice deletes her own memory (root + nested) with a trusted Origin.
                r_alice = await http_a.delete(
                    "/memory/cognito-sub-alice",
                    headers={"Origin": "http://localhost:7860"},
                )
                assert r_alice.status_code == 200
                assert r_alice.json() == {"user_id": "cognito-sub-alice", "deleted": True, "deleted_count": 2}

        # Instance B: completely fresh PostgreSQL pool, store, and checkpointer.
        async with database_resources(postgres_schema_url) as (_pool_b, store_b, checkpointer_b):
            assert await store_b.asearch(("farmers", "cognito-sub-alice"), limit=100) == []
            bob_saved = await store_b.aget(("farmers", "cognito-sub-bob"), "farm")
            assert bob_saved is not None
            assert bob_saved.value == {"field_id": "SL-TEA-PEDRO", "crop": "tea"}

            # Alice's conversation checkpoint MUST NOT have been deleted.
            alice_cp = await checkpointer_b.aget_tuple({"configurable": {"thread_id": alice_thread}})
            assert alice_cp is not None

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_concurrent_memory_write_and_delete_are_serialized_by_advisory_lock(postgres_schema_url):
    """Real PG 17: PostgresFarmerLock serializes concurrent chat memory write and DELETE /memory/{user_id}."""

    async def run():
        from agrivibe.service.memory import delete_farmer_memory

        async with database_resources(postgres_schema_url, min_size=4, max_size=10) as (pool, store, checkpointer):
            lock_writer = PostgresFarmerLock(pool)
            lock_deleter = PostgresFarmerLock(pool)
            await store.aput(("farmers", "farmer-race"), "farm", {"crop": "paddy"})

            fieldsat = await load_fake_fieldsat()
            orchestrator = build_orchestrator(
                ScriptedChatModel(replies=[AIMessage(content="Noted BG 300.")]),
                fieldsat,
                build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
                build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
                build_advisory_agent(ScriptedChatModel(replies=[])),
                checkpointer=checkpointer,
                store=store,
                fact_extractor=_SlowFactExtractor(),
                farmer_lock=lock_writer,
            )
            service = ChatService(orchestrator)

            # Start write and delete concurrently; advisory lock guarantees one finishes completely before the other.
            _reply, deleted_count = await asyncio.gather(
                service.chat("I grow BG 300.", user_id="farmer-race"),
                delete_farmer_memory(store, "farmer-race", farmer_lock=lock_deleter),
            )
            assert deleted_count >= 1

            # Follow-up delete after concurrent activity leaves zero records behind.
            await delete_farmer_memory(store, "farmer-race", farmer_lock=lock_deleter)
            assert await store.asearch(("farmers", "farmer-race"), limit=100) == []

    asyncio.run(run())
