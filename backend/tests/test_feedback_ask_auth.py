"""Phase 4.3.1: Authentication enforcement tests for POST /feedback and POST /ask."""

from __future__ import annotations

import base64
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agrivibe.api.ask import router as ask_router
from agrivibe.api.feedback import router as feedback_router
from agrivibe.auth.pkce import hash_token
from agrivibe.auth.store import AuthSession
from agrivibe.config import Settings
from agrivibe.dependencies import get_answer_service, get_chat_service, get_settings
from agrivibe.models.ask import AskResponse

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
        cognito_user_pool_id="ap-southeast-2_RouteAuth1",
        cognito_client_id="route-auth-client",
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

    def add(self, raw_token: str, *, user_id: str, expires_in_seconds: int = 3600, revoked: bool = False) -> None:
        now = datetime.now(UTC)
        session = AuthSession(
            session_id=uuid4(),
            user_id=user_id,
            created_at=now - timedelta(minutes=1),
            expires_at=now + timedelta(seconds=expires_in_seconds),
        )
        self._sessions[hash_token(raw_token)] = (session, revoked)

    async def get_session(self, raw_token: str) -> AuthSession | None:
        entry = self._sessions.get(hash_token(raw_token))
        if entry is None:
            return None
        session, revoked = entry
        if revoked or session.expires_at <= datetime.now(UTC):
            return None
        return session


class _FakeObservability:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool, str | None]] = []

    def feedback(self, trace_id: str, positive: bool, comment: str | None = None) -> None:
        self.calls.append((trace_id, positive, comment))


class _FakeAnswerService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def ask(self, question: str, thread_id: str | None = None) -> AskResponse:
        self.calls.append((question, thread_id))
        return AskResponse(
            question=question,
            thread_id=thread_id or "thread-ask-1",
            found=True,
            answer="Stub answer.",
            sentences=[],
            sources=[],
            searches=[],
        )


def _build_app(*, auth_enabled: bool, auth_store: object | None = None):
    obs = _FakeObservability()
    chat_service = SimpleNamespace(observability=obs)
    answer_service = _FakeAnswerService()

    app = FastAPI()
    app.include_router(feedback_router)
    app.include_router(ask_router)
    app.state.auth_store = auth_store
    app.dependency_overrides[get_settings] = lambda: _settings(auth_enabled=auth_enabled)
    app.dependency_overrides[get_chat_service] = lambda: chat_service
    app.dependency_overrides[get_answer_service] = lambda: answer_service
    return app, obs, answer_service


def test_feedback_and_ask_require_valid_session_when_auth_enabled(caplog):
    auth_store = _FakeAuthStore()
    valid_token = "valid-farmer-session-token-xyz"
    auth_store.add(valid_token, user_id="cognito-sub-farmer-1")
    auth_store.add("expired-tok", user_id="cognito-sub-farmer-1", expires_in_seconds=-10)
    auth_store.add("revoked-tok", user_id="cognito-sub-farmer-1", revoked=True)

    app, obs, answer_service = _build_app(auth_enabled=True, auth_store=auth_store)

    # Missing, invalid, expired, and revoked sessions are all rejected with 401.
    for client in (
        TestClient(app),
        TestClient(app, cookies={"agrivibe_session": "unknown-tok"}),
        TestClient(app, cookies={"agrivibe_session": "expired-tok"}),
        TestClient(app, cookies={"agrivibe_session": "revoked-tok"}),
    ):
        r_fb = client.post("/feedback", json={"trace_id": "t-1", "positive": True})
        assert r_fb.status_code == 401
        r_ask = client.post("/ask", json={"question": "When do subsidy claims close?"})
        assert r_ask.status_code == 401

    assert obs.calls == []
    assert answer_service.calls == []

    # Valid authenticated session succeeds for both endpoints without leaking session tokens.
    authed = TestClient(app, cookies={"agrivibe_session": valid_token})
    with caplog.at_level("DEBUG"):
        r_fb_ok = authed.post("/feedback", json={"trace_id": "t-1", "positive": True, "comment": "helpful"})
        assert r_fb_ok.status_code == 204
        assert obs.calls == [("t-1", True, "helpful")]

        r_ask_ok = authed.post("/ask", json={"question": "When do subsidy claims close?"})
        assert r_ask_ok.status_code == 200
        assert r_ask_ok.json()["thread_id"] == "thread-ask-1"
        assert answer_service.calls == [("When do subsidy claims close?", None)]

    assert valid_token not in r_ask_ok.text
    assert valid_token not in caplog.text


def test_feedback_and_ask_allow_unauthenticated_requests_when_auth_disabled():
    app, obs, answer_service = _build_app(auth_enabled=False, auth_store=None)
    client = TestClient(app)

    r_fb = client.post("/feedback", json={"trace_id": "t-dev", "positive": False})
    assert r_fb.status_code == 204
    assert obs.calls == [("t-dev", False, None)]

    r_ask = client.post("/ask", json={"question": "How often should I prune tea?"})
    assert r_ask.status_code == 200
    assert r_ask.json()["question"] == "How often should I prune tea?"
    assert answer_service.calls == [("How often should I prune tea?", None)]
