"""Tests for Phase 3.2b.6: Secure POST /chat identity enforcement."""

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
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from psycopg_pool import PoolTimeout

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.agents.weather import build_weather_agent
from agrivibe.api.chat import _sync_thread_metadata
from agrivibe.api.chat import router as chat_router
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.pkce import hash_token
from agrivibe.auth.store import AuthSession, AuthStoreError, PostgresAuthStore
from agrivibe.config import Settings
from agrivibe.db.postgres import database_resources
from agrivibe.dependencies import get_chat_service, get_settings
from agrivibe.models.chat import ChatResponse
from agrivibe.service.chatting import ChatService
from agrivibe.service.farmer_lock import PoolLockBudget, PostgresFarmerLock
from agrivibe.service.thread_lock import PerThreadAsyncLock, PostgresThreadLock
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
        cognito_user_pool_id="ap-southeast-2_ChatAuth1",
        cognito_client_id="chat-auth-client",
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


class _RecordingChatService:
    """Fake ChatService that records exact (message, user_id, thread_id) arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str | None]] = []

    async def chat(
        self,
        message: str,
        user_id: str,
        thread_id: str | None = None,
        *,
        enforce_thread_ownership: bool = False,
    ) -> ChatResponse:
        self.calls.append((message, user_id, thread_id))
        return ChatResponse(
            message=message,
            user_id=user_id,
            thread_id=thread_id or "thread-recorded-1",
            answer="Recorded reply.",
            tools_called=[],
            requirements=None,
            findings={},
            trace_id=None,
            guardrails=[],
        )


class _FakeAuthStore:
    def __init__(self) -> None:
        self._sessions: dict[str, tuple[AuthSession, bool]] = {}
        self._thread_owners: dict[str, str] = {}
        self.turn_updates: list[dict[str, object]] = []
        self.record_turn_error: Exception | None = None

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

    async def claim_or_verify_thread(self, *, thread_id: str, user_id: str) -> bool:
        owner = self._thread_owners.setdefault(thread_id, user_id)
        return owner == user_id

    async def record_thread_turn(
        self,
        *,
        thread_id: str,
        user_id: str,
        first_message: str | None = None,
        turn_count: int | None = None,
    ):
        if self.record_turn_error is not None:
            raise self.record_turn_error
        self.turn_updates.append(
            {
                "thread_id": thread_id,
                "user_id": user_id,
                "first_message": first_message,
                "turn_count": turn_count,
            }
        )


def _build_app(
    *,
    auth_enabled: bool,
    chat_service: object,
    auth_store: object | None = None,
    thread_lock: object | None = None,
) -> FastAPI:
    app = FastAPI()
    app.include_router(chat_router)
    app.state.auth_store = auth_store
    app.state.thread_lock = thread_lock
    app.dependency_overrides[get_settings] = lambda: _settings(auth_enabled=auth_enabled)
    app.dependency_overrides[get_chat_service] = lambda: chat_service
    return app


def test_authenticated_chat_uses_verified_session_user_id_when_omitted_in_body():
    auth_store = _FakeAuthStore()
    auth_store.add("valid-tok-1", user_id="cognito-sub-farmer-1")
    chat_service = _RecordingChatService()
    app = _build_app(auth_enabled=True, chat_service=chat_service, auth_store=auth_store)
    client = TestClient(app, cookies={"agrivibe_session": "valid-tok-1"})

    res = client.post("/chat", json={"message": "How is my paddy field?", "thread_id": "t-1"})

    assert res.status_code == 200
    body = res.json()
    assert body["user_id"] == "cognito-sub-farmer-1"
    assert body["thread_id"] == "t-1"
    assert body["answer"] == "Recorded reply."
    assert chat_service.calls == [("How is my paddy field?", "cognito-sub-farmer-1", "t-1")]


def test_authenticated_chat_accepts_matching_body_user_id():
    auth_store = _FakeAuthStore()
    auth_store.add("valid-tok-2", user_id="cognito-sub-farmer-2")
    chat_service = _RecordingChatService()
    app = _build_app(auth_enabled=True, chat_service=chat_service, auth_store=auth_store)
    client = TestClient(app, cookies={"agrivibe_session": "valid-tok-2"})

    res = client.post("/chat", json={"message": "Hello", "user_id": "cognito-sub-farmer-2"})

    assert res.status_code == 200
    assert len(chat_service.calls) == 1
    msg, uid, tid = chat_service.calls[0]
    assert msg == "Hello"
    assert uid == "cognito-sub-farmer-2"
    assert isinstance(tid, str) and tid


def test_authenticated_chat_rejects_spoofed_body_user_id_with_403():
    auth_store = _FakeAuthStore()
    auth_store.add("valid-tok-a", user_id="cognito-sub-farmer-a")
    chat_service = _RecordingChatService()
    app = _build_app(auth_enabled=True, chat_service=chat_service, auth_store=auth_store)
    client = TestClient(app, cookies={"agrivibe_session": "valid-tok-a"})

    res = client.post(
        "/chat",
        json={"message": "Show me farmer B's field.", "user_id": "cognito-sub-farmer-b"},
    )

    assert res.status_code == 403
    assert res.json() == {"detail": "Cannot act on behalf of another farmer."}
    assert chat_service.calls == []


def test_authenticated_chat_returns_401_for_missing_invalid_expired_and_revoked_sessions():
    auth_store = _FakeAuthStore()
    auth_store.add("expired-tok", user_id="sub-exp", expires_in_seconds=-5)
    auth_store.add("revoked-tok", user_id="sub-rev", revoked=True)
    chat_service = _RecordingChatService()
    app = _build_app(auth_enabled=True, chat_service=chat_service, auth_store=auth_store)

    # Missing session
    assert TestClient(app).post("/chat", json={"message": "Hi"}).status_code == 401
    # Invalid session
    assert TestClient(app, cookies={"agrivibe_session": "unknown-tok"}).post("/chat", json={"message": "Hi"}).status_code == 401
    # Expired session
    assert TestClient(app, cookies={"agrivibe_session": "expired-tok"}).post("/chat", json={"message": "Hi"}).status_code == 401
    # Revoked session
    assert TestClient(app, cookies={"agrivibe_session": "revoked-tok"}).post("/chat", json={"message": "Hi"}).status_code == 401

    assert chat_service.calls == []


def test_authenticated_chat_accesses_only_verified_farmers_langgraph_namespace():
    """End-to-end check with real ChatService + InMemoryStore verifying namespace isolation."""
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "cognito-sub-alice"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"}))
    asyncio.run(store.aput(("farmers", "cognito-sub-bob"), "farm", {"field_id": "SL-TEA-PEDRO", "crop": "tea"}))

    fieldsat = asyncio.run(load_fake_fieldsat())
    model = ScriptedChatModel(replies=[AIMessage(content="Hello Alice.")])
    orchestrator = build_orchestrator(
        model,
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
        build_advisory_agent(ScriptedChatModel(replies=[])),
        checkpointer=InMemorySaver(),
        store=store,
    )
    real_chat_service = ChatService(orchestrator)

    auth_store = _FakeAuthStore()
    auth_store.add("alice-session-token", user_id="cognito-sub-alice")
    app = _build_app(auth_enabled=True, chat_service=real_chat_service, auth_store=auth_store)
    client = TestClient(app, cookies={"agrivibe_session": "alice-session-token"})

    res = client.post("/chat", json={"message": "Hi"})

    assert res.status_code == 200
    assert res.json()["user_id"] == "cognito-sub-alice"
    system_prompt = model.received[0][0].text
    assert "SL-PADDY-MINNERIYA (paddy)" in system_prompt
    assert "SL-TEA-PEDRO" not in system_prompt


def test_auth_disabled_mode_preserves_existing_chat_contract_and_requires_body_user_id():
    chat_service = _RecordingChatService()
    app = _build_app(auth_enabled=False, chat_service=chat_service, auth_store=None)
    client = TestClient(app)

    # Omitting user_id in unauthenticated mode still returns 422.
    missing_res = client.post("/chat", json={"message": "Hi"})
    assert missing_res.status_code == 422
    assert chat_service.calls == []

    # Supplying user_id works exactly as before.
    ok_res = client.post("/chat", json={"message": "Hi", "user_id": "farmer-001", "thread_id": "t-dev"})
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["user_id"] == "farmer-001"
    assert body["thread_id"] == "t-dev"
    assert body["answer"] == "Recorded reply."
    assert chat_service.calls == [("Hi", "farmer-001", "t-dev")]


def test_thread_ownership_enforced_with_real_checkpointer_and_farmer_memory_isolation():
    """Alice owns her thread; Bob cannot read or overwrite it; Bob's new thread belongs to Bob."""
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "cognito-sub-alice"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"}))
    asyncio.run(store.aput(("farmers", "cognito-sub-bob"), "farm", {"field_id": "SL-TEA-PEDRO", "crop": "tea"}))

    checkpointer = InMemorySaver()
    fieldsat = asyncio.run(load_fake_fieldsat())
    model = ScriptedChatModel(
        replies=[
            AIMessage(content="Alice turn 1 reply."),
            AIMessage(content="Alice turn 2 reply."),
            AIMessage(content="Bob turn 1 reply."),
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
    )
    real_chat_service = ChatService(orchestrator)

    auth_store = _FakeAuthStore()
    auth_store.add("alice-tok", user_id="cognito-sub-alice")
    auth_store.add("bob-tok", user_id="cognito-sub-bob")
    app = _build_app(auth_enabled=True, chat_service=real_chat_service, auth_store=auth_store)

    alice_client = TestClient(app, cookies={"agrivibe_session": "alice-tok"})
    bob_client = TestClient(app, cookies={"agrivibe_session": "bob-tok"})

    # 1. Alice creates a conversation.
    r1 = alice_client.post("/chat", json={"message": "Alice secret paddy question."})
    assert r1.status_code == 200
    alice_thread = r1.json()["thread_id"]
    tup_alice = asyncio.run(checkpointer.aget_tuple({"configurable": {"thread_id": alice_thread}}))
    assert tup_alice is not None
    assert tup_alice.metadata["owner_user_id"] == "cognito-sub-alice"

    # 2. Alice continues her own conversation.
    r2 = alice_client.post("/chat", json={"message": "Alice follow-up.", "thread_id": alice_thread})
    assert r2.status_code == 200
    assert r2.json()["thread_id"] == alice_thread
    assert r2.json()["answer"] == "Alice turn 2 reply."

    # 3 & 4. Bob cannot access or overwrite Alice's thread.
    r_bob_steal = bob_client.post("/chat", json={"message": "Bob intruding!", "thread_id": alice_thread})
    assert r_bob_steal.status_code == 403
    assert r_bob_steal.json() == {"detail": "Access to this conversation thread is forbidden."}

    # Verify Alice's checkpoint was NOT overwritten or mutated by Bob.
    alice_state = asyncio.run(orchestrator.aget_state({"configurable": {"thread_id": alice_thread}}))
    alice_humans = [m.text for m in alice_state.values["messages"] if m.type == "human"]
    assert alice_humans == ["Alice secret paddy question.", "Alice follow-up."]

    # 5. Bob creates a new thread; it is bound to Bob and uses Bob's isolated farmer memory.
    r_bob_new = bob_client.post("/chat", json={"message": "Bob tea question."})
    assert r_bob_new.status_code == 200
    bob_thread = r_bob_new.json()["thread_id"]
    assert bob_thread != alice_thread
    tup_bob = asyncio.run(checkpointer.aget_tuple({"configurable": {"thread_id": bob_thread}}))
    assert tup_bob is not None
    assert tup_bob.metadata["owner_user_id"] == "cognito-sub-bob"

    bob_prompt = model.received[2][0].text
    assert "SL-TEA-PEDRO (tea)" in bob_prompt
    assert "SL-PADDY-MINNERIYA" not in bob_prompt

    # Alice cannot access Bob's newly created thread either.
    assert alice_client.post("/chat", json={"message": "Alice intruding!", "thread_id": bob_thread}).status_code == 403


def test_thread_ownership_fails_closed_for_legacy_unowned_checkpoint():
    """An existing checkpoint without owner_user_id metadata is rejected when auth is enabled."""
    checkpointer = InMemorySaver()
    fieldsat = asyncio.run(load_fake_fieldsat())
    model = ScriptedChatModel(replies=[AIMessage(content="Legacy reply.")])
    orchestrator = build_orchestrator(
        model,
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
        build_advisory_agent(ScriptedChatModel(replies=[])),
        checkpointer=checkpointer,
        store=InMemoryStore(),
    )
    # Create a legacy checkpoint with NO owner_user_id metadata.
    legacy_thread = "legacy-thread-no-owner"
    asyncio.run(
        orchestrator.ainvoke(
            {"messages": [{"role": "user", "content": "Legacy turn"}], "findings": {}, "memory_update": None},
            {"configurable": {"thread_id": legacy_thread}},
            context=FarmerContext(user_id="legacy-farmer"),
        )
    )

    auth_store = _FakeAuthStore()
    auth_store.add("bob-tok", user_id="cognito-sub-bob")
    app = _build_app(auth_enabled=True, chat_service=ChatService(orchestrator), auth_store=auth_store)
    bob_client = TestClient(app, cookies={"agrivibe_session": "bob-tok"})

    res = bob_client.post("/chat", json={"message": "Try legacy thread", "thread_id": legacy_thread})
    assert res.status_code == 403


@pytest.mark.postgres
def test_thread_ownership_enforced_with_real_postgres_checkpointer(postgres_schema_url):
    """Real AsyncPostgresSaver persists owner_user_id and blocks cross-farmer thread access."""

    async def run():
        async with database_resources(postgres_schema_url) as (_pool, store, checkpointer):
            fieldsat = await load_fake_fieldsat()
            model = ScriptedChatModel(
                replies=[
                    AIMessage(content="Alice PG reply 1."),
                    AIMessage(content="Alice PG reply 2."),
                    AIMessage(content="Bob PG reply 1."),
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
            )
            service = ChatService(orchestrator)

            r1 = await service.chat("Alice PG turn 1.", "cognito-sub-alice", enforce_thread_ownership=True)
            alice_thread = r1.thread_id
            r2 = await service.chat("Alice PG turn 2.", "cognito-sub-alice", alice_thread, enforce_thread_ownership=True)
            assert r2.thread_id == alice_thread

            from agrivibe.service.chatting import ThreadAccessDeniedError

            with pytest.raises(ThreadAccessDeniedError):
                await service.chat("Bob PG attack!", "cognito-sub-bob", alice_thread, enforce_thread_ownership=True)

            # Alice's PostgreSQL checkpoint remains intact and unmodified.
            state = await orchestrator.aget_state({"configurable": {"thread_id": alice_thread}})
            assert [m.text for m in state.values["messages"] if m.type == "human"] == [
                "Alice PG turn 1.",
                "Alice PG turn 2.",
            ]

            # Bob's new thread is persisted with Bob as owner.
            r_bob = await service.chat("Bob PG turn 1.", "cognito-sub-bob", enforce_thread_ownership=True)
            bob_tup = await checkpointer.aget_tuple({"configurable": {"thread_id": r_bob.thread_id}})
            assert bob_tup is not None
            assert bob_tup.metadata["owner_user_id"] == "cognito-sub-bob"

    asyncio.run(run())


@pytest.mark.postgres
def test_concurrent_thread_claim_allows_one_owner_and_returns_403_to_loser(postgres_schema_url):
    """Concurrent POST /chat requests for the same unused thread_id atomically pick one owner and 403 the other."""

    async def run():
        contested_thread = f"contested-thread-{uuid4().hex[:8]}"
        cipher = AuthSecretCipher(active_key_id="k1", active_key=bytes(range(32)))

        async with database_resources(postgres_schema_url, min_size=5, max_size=10) as (pool, store, checkpointer):
            auth_store = PostgresAuthStore(pool, cipher)
            await auth_store.setup()

            alice_sess = await auth_store.create_session(user_id="cognito-sub-alice", max_age_seconds=3600)
            bob_sess = await auth_store.create_session(user_id="cognito-sub-bob", max_age_seconds=3600)

            fieldsat = await load_fake_fieldsat()
            model = ScriptedChatModel(
                replies=[
                    AIMessage(content="Winner turn 1 reply."),
                    AIMessage(content="Winner turn 2 reply."),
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
            )
            app = _build_app(auth_enabled=True, chat_service=ChatService(orchestrator), auth_store=auth_store)

            async with (
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://localhost:8000",
                    cookies={"agrivibe_session": alice_sess.raw_token},
                ) as alice_http,
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://localhost:8000",
                    cookies={"agrivibe_session": bob_sess.raw_token},
                ) as bob_http,
            ):
                res_alice, res_bob = await asyncio.gather(
                    alice_http.post("/chat", json={"message": "Alice claims thread.", "thread_id": contested_thread}),
                    bob_http.post("/chat", json={"message": "Bob claims thread.", "thread_id": contested_thread}),
                )

                statuses = sorted([res_alice.status_code, res_bob.status_code])
                assert statuses == [200, 403]

                if res_alice.status_code == 200:
                    winner_id, winner_msg, winner_http = "cognito-sub-alice", "Alice claims thread.", alice_http
                    loser_msg, loser_http = "Bob claims thread.", bob_http
                else:
                    winner_id, winner_msg, winner_http = "cognito-sub-bob", "Bob claims thread.", bob_http
                    loser_msg, loser_http = "Alice claims thread.", alice_http

                # Verify PostgreSQL chat_threads and checkpoint belong exclusively to winner.
                async with pool.connection() as conn:
                    cur = await conn.execute(
                        "SELECT owner_user_id FROM chat_threads WHERE thread_id = %s",
                        (contested_thread,),
                    )
                    row = await cur.fetchone()
                assert row is not None
                assert row["owner_user_id"] == winner_id

                tup = await checkpointer.aget_tuple({"configurable": {"thread_id": contested_thread}})
                assert tup is not None
                assert tup.metadata["owner_user_id"] == winner_id
                state = await orchestrator.aget_state({"configurable": {"thread_id": contested_thread}})
                human_msgs = [m.text for m in state.values["messages"] if m.type == "human"]
                assert human_msgs == [winner_msg]
                assert loser_msg not in human_msgs

                # Winner can continue normally; loser continues to get 403.
                follow_up = await winner_http.post(
                    "/chat", json={"message": "Winner follow-up.", "thread_id": contested_thread}
                )
                assert follow_up.status_code == 200
                assert follow_up.json()["thread_id"] == contested_thread

                retry_loser = await loser_http.post(
                    "/chat", json={"message": "Loser retry.", "thread_id": contested_thread}
                )
                assert retry_loser.status_code == 403

    asyncio.run(run())


# --- Phase 4.4.3.3.2: POST /chat thread locking & metadata integration tests ---


def test_chat_lock_timeout_and_db_error_return_409_and_503_without_running_chat():
    class _FailingLock:
        def __init__(self, error: Exception):
            self._error = error

        @asynccontextmanager
        async def acquire(self, thread_id: str):
            raise self._error
            yield  # pragma: no cover

    for exc, expected_status in (
        (TimeoutError("lock busy"), 409),
        (psycopg.OperationalError("db down secret-pw"), 503),
        (PoolTimeout("pool exhausted secret-pw"), 503),
    ):
        auth_store = _FakeAuthStore()
        auth_store.add("tok-1", user_id="sub-farmer-1")
        chat_service = _RecordingChatService()
        app = _build_app(
            auth_enabled=True,
            chat_service=chat_service,
            auth_store=auth_store,
            thread_lock=_FailingLock(exc),
        )
        client = TestClient(app, cookies={"agrivibe_session": "tok-1"})
        res = client.post("/chat", json={"message": "Hello", "thread_id": "t-busy"})
        assert res.status_code == expected_status
        assert "secret-pw" not in res.text
        assert chat_service.calls == []
        assert auth_store.turn_updates == []


def test_chat_failed_execution_does_not_update_metadata_and_releases_thread_lock():
    class _ExplodingChatService:
        async def chat(self, message, user_id, thread_id=None, *, enforce_thread_ownership=False):
            raise RuntimeError("simulated model outage")

    auth_store = _FakeAuthStore()
    auth_store.add("tok-1", user_id="sub-farmer-1")
    thread_lock = PerThreadAsyncLock()
    app = _build_app(
        auth_enabled=True,
        chat_service=_ExplodingChatService(),
        auth_store=auth_store,
        thread_lock=thread_lock,
    )
    client = TestClient(app, cookies={"agrivibe_session": "tok-1"}, raise_server_exceptions=False)
    res = client.post("/chat", json={"message": "Hello", "thread_id": "t-err"})
    assert res.status_code == 500
    assert auth_store.turn_updates == []
    assert thread_lock.active_lock_count == 0


def test_chat_metadata_and_checkpoint_failures_do_not_break_200_or_fallback_to_increment(caplog):
    class _FakeCheckpointer:
        def __init__(self, *, cp_tuple=None, error: Exception | None = None):
            self._cp_tuple = cp_tuple
            self._error = error

        async def aget_tuple(self, config):
            if self._error is not None:
                raise self._error
            return self._cp_tuple

    # Case 1: Checkpoint retrieval fails after successful chat -> logs warning, skips record_thread_turn, returns 200.
    auth_store_1 = _FakeAuthStore()
    auth_store_1.add("tok-1", user_id="sub-1")
    svc_1 = _RecordingChatService()
    svc_1.orchestrator = SimpleNamespace(checkpointer=_FakeCheckpointer(error=RuntimeError("cp-secret-fail")))  # type: ignore[attr-defined]
    app_1 = _build_app(auth_enabled=True, chat_service=svc_1, auth_store=auth_store_1, thread_lock=PerThreadAsyncLock())

    with caplog.at_level("WARNING", logger="agrivibe.api.chat"):
        res_1 = TestClient(app_1, cookies={"agrivibe_session": "tok-1"}).post(
            "/chat", json={"message": "My secret paddy note"}
        )
    assert res_1.status_code == 200
    assert res_1.json()["answer"] == "Recorded reply."
    assert auth_store_1.turn_updates == []
    assert "cp-secret-fail" not in caplog.text
    assert "My secret paddy note" not in caplog.text

    # Case 2: record_thread_turn raises AuthStoreError after successful chat -> logs sanitized warning, returns 200.
    caplog.clear()
    cp_ok = SimpleNamespace(
        metadata={"owner_user_id": "sub-2"},
        checkpoint={
            "channel_values": {
                "messages": [
                    HumanMessage(content="Original opening question"),
                    AIMessage(content="Answer 1"),
                ]
            }
        },
    )
    auth_store_2 = _FakeAuthStore()
    auth_store_2.add("tok-2", user_id="sub-2")
    auth_store_2.record_turn_error = AuthStoreError("db metadata write failed")
    svc_2 = _RecordingChatService()
    svc_2.orchestrator = SimpleNamespace(checkpointer=_FakeCheckpointer(cp_tuple=cp_ok))  # type: ignore[attr-defined]
    app_2 = _build_app(auth_enabled=True, chat_service=svc_2, auth_store=auth_store_2, thread_lock=PerThreadAsyncLock())

    with caplog.at_level("WARNING", logger="agrivibe.api.chat"):
        res_2 = TestClient(app_2, cookies={"agrivibe_session": "tok-2"}).post(
            "/chat", json={"message": "Follow-up message", "thread_id": "t-meta-err"}
        )
    assert res_2.status_code == 200
    assert "Failed to persist conversation metadata (AuthStoreError)." in caplog.text


def test_sync_thread_metadata_counts_only_completed_turns_recovers_earliest_title_and_is_idempotent():
    # Checkpoint has 1 completed turn followed by 1 interrupted/incomplete turn (no AI reply).
    cp_mixed = SimpleNamespace(
        checkpoint={
            "channel_values": {
                "messages": [
                    HumanMessage(content="First farmer question about Kurunegala"),
                    AIMessage(content="First complete answer."),
                    HumanMessage(content="Interrupted second question"),
                ]
            }
        }
    )

    class _StaticCheckpointer:
        async def aget_tuple(self, config):
            return cp_mixed

    auth_store = _FakeAuthStore()

    async def run():
        await _sync_thread_metadata(
            auth_store=auth_store,  # type: ignore[arg-type]
            checkpointer=_StaticCheckpointer(),
            thread_id="t-idemp",
            user_id="sub-1",
        )
        await _sync_thread_metadata(
            auth_store=auth_store,  # type: ignore[arg-type]
            checkpointer=_StaticCheckpointer(),
            thread_id="t-idemp",
            user_id="sub-1",
        )

    asyncio.run(run())
    assert len(auth_store.turn_updates) == 2
    for call in auth_store.turn_updates:
        assert call["turn_count"] == 1
        assert call["first_message"] == "First farmer question about Kurunegala"


def test_chat_releases_thread_lock_on_cancellation():
    started = asyncio.Event()

    class _BlockingChatService:
        async def chat(self, message, user_id, thread_id=None, *, enforce_thread_ownership=False):
            started.set()
            await asyncio.Future()

    async def run():
        auth_store = _FakeAuthStore()
        auth_store.add("tok-c", user_id="sub-cancel")
        thread_lock = PerThreadAsyncLock()
        app = _build_app(
            auth_enabled=True,
            chat_service=_BlockingChatService(),
            auth_store=auth_store,
            thread_lock=thread_lock,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            cookies={"agrivibe_session": "tok-c"},
        ) as client:
            task = asyncio.create_task(client.post("/chat", json={"message": "Wait", "thread_id": "t-cancel"}))
            await asyncio.wait_for(started.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert thread_lock.active_lock_count == 0
        assert auth_store.turn_updates == []

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_chat_updates_metadata_preserves_original_title_and_serializes_same_thread(postgres_schema_url):
    """Real PG 17: authenticated /chat updates metadata, recovers Turn 1 title on retry, and serializes same-thread calls."""

    async def run():
        suffix = uuid4().hex[:8]
        farmer_id = f"cognito-sub-meta-{suffix}"
        thread_id = f"thread-meta-{suffix}"
        cipher = AuthSecretCipher(active_key_id="k1", active_key=bytes(range(32)))

        async with database_resources(postgres_schema_url, min_size=2, max_size=6) as (pool, store, checkpointer):
            budget = PoolLockBudget(pool)
            farmer_lock = PostgresFarmerLock(pool, lock_budget=budget)
            thread_lock = PostgresThreadLock(pool, lock_budget=budget)

            auth_store = PostgresAuthStore(pool, cipher)
            await auth_store.setup()
            sess = await auth_store.create_session(user_id=farmer_id, max_age_seconds=3600)

            fieldsat = await load_fake_fieldsat()
            model = ScriptedChatModel(
                replies=[
                    AIMessage(content="Reply 1."),
                    AIMessage(content="Reply 2."),
                    AIMessage(content="Reply 3."),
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
                chat_service=ChatService(orchestrator),
                auth_store=auth_store,
                thread_lock=thread_lock,
            )

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess.raw_token},
            ) as client:
                # Turn 1: simulate Turn 1 metadata write failing -> title stays default, HTTP 200 still returned.
                orig_record = auth_store.record_thread_turn

                async def fail_once(**kwargs):
                    raise AuthStoreError("transient metadata failure")

                auth_store.record_thread_turn = fail_once  # type: ignore[method-assign]
                r1 = await client.post(
                    "/chat",
                    json={"message": "My Kurunegala paddy field is yellowing", "thread_id": thread_id},
                )
                assert r1.status_code == 200
                meta_after_t1 = await auth_store.get_thread(thread_id=thread_id, user_id=farmer_id)
                assert meta_after_t1 is not None
                assert meta_after_t1.title == "New conversation"
                assert meta_after_t1.turn_count == 0

                # Restore metadata writer and send 2 concurrent turns on the same thread -> serialized,
                # Turn 1 title recovered from checkpoint, authoritative turn_count == 3.
                auth_store.record_thread_turn = orig_record  # type: ignore[method-assign]
                r2, r3 = await asyncio.gather(
                    client.post("/chat", json={"message": "Follow-up A", "thread_id": thread_id}),
                    client.post("/chat", json={"message": "Follow-up B", "thread_id": thread_id}),
                )
                assert r2.status_code == 200
                assert r3.status_code == 200

            meta_final = await auth_store.get_thread(thread_id=thread_id, user_id=farmer_id)
            assert meta_final is not None
            assert meta_final.title == "My Kurunegala paddy field is yellowing"
            assert meta_final.turn_count == 3
            assert meta_final.last_message_at is not None
            assert meta_final.updated_at >= meta_final.created_at

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_different_threads_execute_concurrently_within_shared_lock_budget(postgres_schema_url):
    """Real PG 17: two distinct threads run concurrently inside PostgresThreadLock under shared PoolLockBudget."""

    async def run():
        suffix = uuid4().hex[:8]
        farmer_id = f"cognito-sub-par-{suffix}"
        thread_1 = f"thread-par-1-{suffix}"
        thread_2 = f"thread-par-2-{suffix}"
        cipher = AuthSecretCipher(active_key_id="k1", active_key=bytes(range(32)))

        both_running = asyncio.Event()
        active_count = 0
        max_active = 0

        class _BarrierChatService:
            async def chat(self, message, user_id, thread_id=None, *, enforce_thread_ownership=False):
                nonlocal active_count, max_active
                active_count += 1
                max_active = max(max_active, active_count)
                if active_count >= 2:
                    both_running.set()
                try:
                    await asyncio.wait_for(both_running.wait(), timeout=3.0)
                    return ChatResponse(
                        message=message,
                        user_id=user_id,
                        thread_id=thread_id or "t",
                        answer="Parallel reply.",
                        tools_called=[],
                        requirements=None,
                        findings={},
                        trace_id=None,
                        guardrails=[],
                    )
                finally:
                    active_count -= 1

        # max_size=6 -> budget allows 2 thread locks + 2 farmer locks + 2 query connections.
        async with database_resources(postgres_schema_url, min_size=2, max_size=6) as (pool, _store, _cp):
            budget = PoolLockBudget(pool)
            assert budget.max_thread_locks == 2
            thread_lock = PostgresThreadLock(pool, lock_budget=budget)
            auth_store = PostgresAuthStore(pool, cipher)
            await auth_store.setup()
            sess = await auth_store.create_session(user_id=farmer_id, max_age_seconds=3600)

            app = _build_app(
                auth_enabled=True,
                chat_service=_BarrierChatService(),
                auth_store=auth_store,
                thread_lock=thread_lock,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess.raw_token},
            ) as client:
                r1, r2 = await asyncio.gather(
                    client.post("/chat", json={"message": "T1", "thread_id": thread_1}),
                    client.post("/chat", json={"message": "T2", "thread_id": thread_2}),
                )
                assert r1.status_code == 200
                assert r2.status_code == 200

        assert both_running.is_set()
        assert max_active == 2

    asyncio.run(run())
