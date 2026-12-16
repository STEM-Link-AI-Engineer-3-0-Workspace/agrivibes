"""Unit tests for Phase 3.2b.5 Step 2A: FastAPI authentication dependencies."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated
from uuid import uuid4

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from agrivibe.auth.store import AuthSession, AuthStoreError
from agrivibe.config import Settings
from agrivibe.dependencies import get_auth_store, get_current_farmer, get_current_session, get_settings


class _FakeAuthStore:
    """In-memory stub for PostgresAuthStore used to test FastAPI auth dependencies."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self._sessions: dict[str, tuple[AuthSession, bool]] = {}
        self._error = error
        self.received_tokens: list[str] = []

    def add_session(
        self,
        raw_token: str,
        *,
        user_id: str,
        expires_in_seconds: int = 3600,
        revoked: bool = False,
    ) -> AuthSession:
        now = datetime.now(UTC)
        session = AuthSession(
            session_id=uuid4(),
            user_id=user_id,
            created_at=now - timedelta(minutes=1),
            expires_at=now + timedelta(seconds=expires_in_seconds),
        )
        self._sessions[raw_token] = (session, revoked)
        return session

    async def get_session(self, raw_token: str) -> AuthSession | None:
        self.received_tokens.append(raw_token)
        if self._error is not None:
            raise self._error
        entry = self._sessions.get(raw_token)
        if entry is None:
            return None
        session, revoked = entry
        if revoked or session.expires_at <= datetime.now(UTC):
            return None
        return session


def _test_settings(*, cookie_name: str = "agrivibe_session") -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        auth_cookie_name=cookie_name,
    )


def _build_test_app(
    *,
    auth_store: _FakeAuthStore | None,
    cookie_name: str = "agrivibe_session",
) -> FastAPI:
    app = FastAPI()
    app.state.auth_store = auth_store
    app.dependency_overrides[get_settings] = lambda: _test_settings(cookie_name=cookie_name)

    @app.get("/store-check")
    def store_check(store: Annotated[object, Depends(get_auth_store)]):
        return {"has_store": store is auth_store}

    @app.get("/session-check")
    def session_check(session: Annotated[AuthSession, Depends(get_current_session)]):
        return {
            "session_id": str(session.session_id),
            "user_id": session.user_id,
        }

    @app.post("/farmer-check")
    def farmer_check(
        farmer_id: Annotated[str, Depends(get_current_farmer)],
        user_id: str | None = None,
    ):
        return {"farmer_id": farmer_id, "ignored_query_user_id": user_id}

    return app


def test_get_auth_store_returns_configured_store():
    store = _FakeAuthStore()
    client = TestClient(_build_test_app(auth_store=store))

    response = client.get("/store-check")

    assert response.status_code == 200
    assert response.json() == {"has_store": True}


def test_get_auth_store_fails_safely_when_unavailable():
    client = TestClient(_build_test_app(auth_store=None))

    response = client.get("/store-check")

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication service is unavailable."}


def test_get_current_session_returns_401_when_cookie_missing():
    store = _FakeAuthStore()
    client = TestClient(_build_test_app(auth_store=store))

    response = client.get("/session-check")

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required."}
    assert store.received_tokens == []


@pytest.mark.parametrize("bad_cookie", ["", "   "])
def test_get_current_session_returns_401_when_cookie_blank(bad_cookie):
    store = _FakeAuthStore()
    client = TestClient(_build_test_app(auth_store=store), cookies={"agrivibe_session": bad_cookie})

    response = client.get("/session-check")

    assert response.status_code == 401
    assert store.received_tokens == []


def test_get_current_session_returns_401_for_invalid_session_token():
    store = _FakeAuthStore()
    raw_token = "unknown-opaque-session-token-123"
    client = TestClient(_build_test_app(auth_store=store), cookies={"agrivibe_session": raw_token})

    response = client.get("/session-check")

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required."}
    assert raw_token not in response.text
    assert store.received_tokens == [raw_token]


def test_get_current_session_returns_401_for_expired_session():
    store = _FakeAuthStore()
    raw_token = "expired-session-token-456"
    store.add_session(raw_token, user_id="cognito-sub-expired", expires_in_seconds=-10)
    client = TestClient(_build_test_app(auth_store=store), cookies={"agrivibe_session": raw_token})

    response = client.get("/session-check")

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required."}
    assert raw_token not in response.text


def test_get_current_session_returns_401_for_revoked_session():
    store = _FakeAuthStore()
    raw_token = "revoked-session-token-789"
    store.add_session(raw_token, user_id="cognito-sub-revoked", revoked=True)
    client = TestClient(_build_test_app(auth_store=store), cookies={"agrivibe_session": raw_token})

    response = client.get("/session-check")

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required."}
    assert raw_token not in response.text


def test_get_current_session_returns_503_on_auth_store_error_without_leaking_token():
    store = _FakeAuthStore(error=AuthStoreError("Failed to resolve authentication session."))
    raw_token = "secret-session-cookie-xyz"
    client = TestClient(_build_test_app(auth_store=store), cookies={"agrivibe_session": raw_token})

    response = client.get("/session-check")

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication service is unavailable."}
    assert raw_token not in response.text


def test_get_current_session_returns_verified_auth_session_for_valid_cookie():
    store = _FakeAuthStore()
    raw_token = "valid-session-token-abc"
    expected = store.add_session(raw_token, user_id="cognito-sub-farmer-42")
    client = TestClient(
        _build_test_app(auth_store=store, cookie_name="custom_session"),
        cookies={"custom_session": raw_token},
    )

    response = client.get("/session-check")

    assert response.status_code == 200
    assert response.json() == {
        "session_id": str(expected.session_id),
        "user_id": "cognito-sub-farmer-42",
    }


def test_get_current_farmer_uses_verified_session_and_ignores_client_supplied_ids():
    store = _FakeAuthStore()
    raw_token = "valid-farmer-token-def"
    store.add_session(raw_token, user_id="cognito-sub-verified-farmer")
    client = TestClient(_build_test_app(auth_store=store), cookies={"agrivibe_session": raw_token})

    response = client.post(
        "/farmer-check?user_id=spoofed-farmer-query",
        json={"user_id": "spoofed-farmer-body"},
        headers={"X-User-Id": "spoofed-farmer-header"},
    )

    assert response.status_code == 200
    assert response.json()["farmer_id"] == "cognito-sub-verified-farmer"


def test_get_current_farmer_rejects_unauthenticated_client_supplied_identity():
    store = _FakeAuthStore()
    client = TestClient(_build_test_app(auth_store=store))

    response = client.post(
        "/farmer-check?user_id=spoofed-farmer-query",
        json={"user_id": "spoofed-farmer-body"},
        headers={"X-User-Id": "spoofed-farmer-header"},
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required."}
