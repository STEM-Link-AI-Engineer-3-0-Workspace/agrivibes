"""Phase 4.3.2: Authentication hardening tests for POST /search and POST /documents."""

from __future__ import annotations

import base64
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agrivibe.api.knowledge import router as knowledge_router
from agrivibe.auth.pkce import hash_token
from agrivibe.auth.store import AuthSession
from agrivibe.config import Settings
from agrivibe.dependencies import get_knowledge_service, get_settings
from agrivibe.models.knowledge import IndexResponse, SearchResponse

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
        cognito_user_pool_id="ap-southeast-2_KnowAuth1",
        cognito_client_id="know-auth-client",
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


class _FakeKnowledgeService:
    def __init__(self) -> None:
        self.index_calls: list[tuple[str, bytes, str]] = []
        self.search_calls: list[tuple[str, int, str | None, bool]] = []

    def index_pdf(self, filename: str, content: bytes, category: str) -> IndexResponse:
        self.index_calls.append((filename, content, category))
        return IndexResponse(
            doc_id="doc-1",
            filename=filename,
            category=category,  # type: ignore[arg-type]
            pages=1,
            chunks=2,
        )

    def search(self, query: str, k: int, category: str | None, rerank: bool) -> SearchResponse:
        self.search_calls.append((query, k, category, rerank))
        return SearchResponse(hits=[])


def _build_app(*, auth_enabled: bool, auth_store: object | None = None):
    service = _FakeKnowledgeService()
    app = FastAPI()
    app.include_router(knowledge_router)
    app.state.auth_store = auth_store
    app.dependency_overrides[get_settings] = lambda: _settings(auth_enabled=auth_enabled)
    app.dependency_overrides[get_knowledge_service] = lambda: service
    return app, service


def _pdf_upload():
    return {"file": ("guide.pdf", b"%PDF-1.4\nfake", "application/pdf")}, {"category": "cultivation_guide"}


def test_search_requires_valid_session_when_auth_enabled(caplog):
    auth_store = _FakeAuthStore()
    valid_token = "valid-search-session-token-987"
    auth_store.add(valid_token, user_id="cognito-sub-farmer-search")
    auth_store.add("expired-tok", user_id="cognito-sub-farmer-search", expires_in_seconds=-10)
    auth_store.add("revoked-tok", user_id="cognito-sub-farmer-search", revoked=True)

    app, service = _build_app(auth_enabled=True, auth_store=auth_store)

    # Missing, invalid, expired, and revoked sessions return 401.
    for client in (
        TestClient(app),
        TestClient(app, cookies={"agrivibe_session": "unknown-tok"}),
        TestClient(app, cookies={"agrivibe_session": "expired-tok"}),
        TestClient(app, cookies={"agrivibe_session": "revoked-tok"}),
    ):
        res = client.post("/search", json={"query": "urea rate for BG 352"})
        assert res.status_code == 401
    assert service.search_calls == []

    # Valid authenticated session succeeds without leaking session tokens.
    authed = TestClient(app, cookies={"agrivibe_session": valid_token})
    with caplog.at_level("DEBUG"):
        res_ok = authed.post("/search", json={"query": "urea rate for BG 352"})
        assert res_ok.status_code == 200
        assert res_ok.json() == {"hits": []}
        assert service.search_calls == [("urea rate for BG 352", 4, None, True)]

    assert valid_token not in res_ok.text
    assert valid_token not in caplog.text


def test_documents_upload_blocked_for_unauthenticated_and_authenticated_farmers_when_auth_enabled():
    auth_store = _FakeAuthStore()
    auth_store.add("farmer-tok", user_id="cognito-sub-farmer-upload")
    auth_store.add("expired-tok", user_id="cognito-sub-farmer-upload", expires_in_seconds=-10)
    auth_store.add("revoked-tok", user_id="cognito-sub-farmer-upload", revoked=True)

    app, service = _build_app(auth_enabled=True, auth_store=auth_store)

    # Missing, invalid, expired, and revoked sessions are rejected with 401.
    for client in (
        TestClient(app),
        TestClient(app, cookies={"agrivibe_session": "unknown-tok"}),
        TestClient(app, cookies={"agrivibe_session": "expired-tok"}),
        TestClient(app, cookies={"agrivibe_session": "revoked-tok"}),
    ):
        files, data = _pdf_upload()
        res = client.post("/documents", files=files, data=data)
        assert res.status_code == 401

    # Ordinary authenticated farmers are rejected with 403 (uploads disabled when AUTH_ENABLED=true).
    authed = TestClient(app, cookies={"agrivibe_session": "farmer-tok"})
    files, data = _pdf_upload()
    res_farmer = authed.post("/documents", files=files, data=data)
    assert res_farmer.status_code == 403
    assert res_farmer.json() == {"detail": "Document uploads are disabled when authentication is enabled."}
    assert service.index_calls == []


def test_knowledge_routes_preserve_dev_behavior_when_auth_disabled():
    app, service = _build_app(auth_enabled=False, auth_store=None)
    client = TestClient(app)

    res_search = client.post("/search", json={"query": "paddy pests"})
    assert res_search.status_code == 200
    assert res_search.json() == {"hits": []}
    assert service.search_calls == [("paddy pests", 4, None, True)]

    files, data = _pdf_upload()
    res_upload = client.post("/documents", files=files, data=data)
    assert res_upload.status_code == 201
    assert res_upload.json()["doc_id"] == "doc-1"
    assert len(service.index_calls) == 1
