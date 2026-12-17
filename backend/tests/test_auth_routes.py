"""Unit and HTTP route tests for Phase 3.2b.5 Step 2B: Cognito authentication API routes."""

from __future__ import annotations

import base64
import json
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm

from agrivibe.api.auth import router as auth_router
from agrivibe.api.auth import tx_cookie_name
from agrivibe.auth.cognito import CognitoJWKSClient, cognito_issuer_url
from agrivibe.auth.pkce import compute_s256_challenge, generate_opaque_token, hash_token
from agrivibe.auth.store import (
    AuthSession,
    ConsumedOAuthTransaction,
    CreatedAuthSession,
    OAuthTransactionRecord,
)
from agrivibe.config import Settings
from agrivibe.dependencies import get_settings

_TEST_ENC_KEY = base64.urlsafe_b64encode(bytes(range(32))).decode("ascii")
_REGION = "ap-southeast-2"
_USER_POOL_ID = "ap-southeast-2_RouteTest1"
_CLIENT_ID = "route-test-client-id"
_COGNITO_DOMAIN = "https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com"
_PUBLIC_ORIGIN = "http://localhost:8000"
_FRONTEND_URL = "http://localhost:7860"
_REDIRECT_URI = f"{_PUBLIC_ORIGIN}/auth/callback"


def _make_rsa_keypair(kid: str = "kid-route-1") -> tuple[Any, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk["kid"] = kid
    jwk["use"] = "sig"
    jwk["alg"] = "RS256"
    return private_key, jwk


_RSA_PRIVATE, _RSA_JWK = _make_rsa_keypair("kid-route-1")
_WRONG_RSA_PRIVATE, _ = _make_rsa_keypair("kid-route-1")


def _sign_id_token(
    *,
    sub: str = "cognito-sub-farmer-001",
    nonce: str,
    email: str | None = None,
    private_key: Any = _RSA_PRIVATE,
    kid: str = "kid-route-1",
    aud: str = _CLIENT_ID,
    iss: str | None = None,
    token_use: str = "id",
) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "sub": sub,
        "iss": iss or cognito_issuer_url(_REGION, _USER_POOL_ID),
        "aud": aud,
        "token_use": token_use,
        "nonce": nonce,
        "iat": now,
        "exp": now + 3600,
    }
    if email is not None:
        payload["email"] = email
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


def _auth_settings(
    *,
    auth_enabled: bool = True,
    cookie_name: str = "agrivibe_session",
    cookie_secure: bool = False,
    cookie_same_site: str = "lax",
    public_origin: str = _PUBLIC_ORIGIN,
    frontend_url: str = _FRONTEND_URL,
) -> Settings:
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
        cognito_region=_REGION,
        cognito_user_pool_id=_USER_POOL_ID,
        cognito_client_id=_CLIENT_ID,
        cognito_domain=_COGNITO_DOMAIN,
        cognito_redirect_uri=f"{public_origin}/auth/callback",
        auth_public_origin=public_origin,
        auth_frontend_url=frontend_url,
        auth_cookie_name=cookie_name,
        auth_cookie_secure=cookie_secure,
        auth_cookie_same_site=cookie_same_site,
        auth_session_max_age=3600,
        auth_transaction_ttl=600,
        auth_encryption_key_id="k1",
        auth_encryption_key=_TEST_ENC_KEY,
    )


class _FakeAuthStore:
    """In-memory stand-in matching PostgresAuthStore's exact async contract."""

    def __init__(self) -> None:
        self.transactions: dict[tuple[str, str], dict[str, Any]] = {}
        self.sessions: dict[str, dict[str, Any]] = {}

    async def create_transaction(
        self,
        *,
        state: str,
        tx_cookie_token: str,
        code_verifier: str,
        nonce: str,
        ttl_seconds: int,
    ) -> OAuthTransactionRecord:
        now = datetime.now(UTC)
        tx_id = uuid4()
        key = (hash_token(state), hash_token(tx_cookie_token))
        self.transactions[key] = {
            "transaction_id": tx_id,
            "code_verifier": code_verifier,
            "nonce": nonce,
            "created_at": now,
            "expires_at": now + timedelta(seconds=ttl_seconds),
            "consumed": False,
        }
        return OAuthTransactionRecord(
            transaction_id=tx_id,
            created_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
        )

    async def consume_transaction(
        self,
        *,
        state: str,
        tx_cookie_token: str,
    ) -> ConsumedOAuthTransaction | None:
        key = (hash_token(state), hash_token(tx_cookie_token))
        row = self.transactions.get(key)
        if row is None or row["consumed"] or row["expires_at"] <= datetime.now(UTC):
            return None
        row["consumed"] = True
        return ConsumedOAuthTransaction(
            transaction_id=row["transaction_id"],
            code_verifier=row["code_verifier"],
            nonce=row["nonce"],
        )

    async def create_session(
        self,
        *,
        user_id: str,
        max_age_seconds: int,
        email: str | None = None,
    ) -> CreatedAuthSession:
        now = datetime.now(UTC)
        raw_token = generate_opaque_token()
        session = AuthSession(
            session_id=uuid4(),
            user_id=user_id,
            email=email.strip() if isinstance(email, str) and email.strip() else None,
            created_at=now,
            expires_at=now + timedelta(seconds=max_age_seconds),
        )
        self.sessions[hash_token(raw_token)] = {"session": session, "revoked": False}
        return CreatedAuthSession(session=session, raw_token=raw_token)

    async def get_session(self, raw_token: str) -> AuthSession | None:
        row = self.sessions.get(hash_token(raw_token))
        if row is None or row["revoked"] or row["session"].expires_at <= datetime.now(UTC):
            return None
        return row["session"]

    async def revoke_session(self, raw_token: str) -> bool:
        row = self.sessions.get(hash_token(raw_token))
        if row is None or row["revoked"]:
            return False
        row["revoked"] = True
        return True


def _build_app(
    settings: Settings,
    *,
    auth_store: _FakeAuthStore | None = None,
    token_handler: Any = None,
) -> tuple[FastAPI, _FakeAuthStore | None]:
    app = FastAPI()
    app.include_router(auth_router)
    app.dependency_overrides[get_settings] = lambda: settings

    @app.get("/health")
    def health():
        return {"status": "ok"}

    if not settings.auth_enabled:
        app.state.auth_store = None
        app.state.auth_http_client = None
        app.state.jwks_client = None
        return app, None

    store = auth_store if auth_store is not None else _FakeAuthStore()

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/jwks.json"):
            return httpx.Response(200, json={"keys": [_RSA_JWK]})
        if request.url.path.endswith("/oauth2/token"):
            if token_handler is not None:
                return token_handler(request)
            return httpx.Response(500, json={"error": "no token_handler configured"})
        raise AssertionError(f"Unexpected outbound HTTP call: {request.url}")

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_mock_transport),
        follow_redirects=False,
    )
    app.state.auth_store = store
    app.state.auth_http_client = http_client
    app.state.jwks_client = CognitoJWKSClient.from_settings(settings, http_client=http_client)
    return app, store


def _set_cookie_headers(response: httpx.Response) -> list[str]:
    return response.headers.get_list("set-cookie")


def _cookie_header_for(response: httpx.Response, name: str) -> str:
    matches = [hdr for hdr in _set_cookie_headers(response) if hdr.startswith(f"{name}=")]
    assert len(matches) == 1, f"Expected one Set-Cookie header for {name}, got {matches}"
    return matches[0]


# --- Login tests ---


def test_login_redirects_to_cognito_persists_transaction_and_sets_tx_cookie():
    settings = _auth_settings(cookie_same_site="strict")
    app, store = _build_app(settings)
    assert store is not None
    client = TestClient(app)

    res = client.get("/auth/login", follow_redirects=False)

    assert res.status_code == 302
    assert res.headers.get("cache-control") == "no-store"

    location = res.headers["location"]
    parsed = urlsplit(location)
    params = parse_qs(parsed.query)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == f"{_COGNITO_DOMAIN}/oauth2/authorize"
    assert params["response_type"] == ["code"]
    assert params["client_id"] == [_CLIENT_ID]
    assert params["redirect_uri"] == [_REDIRECT_URI]
    assert params["scope"] == ["openid email profile"]
    assert params["code_challenge_method"] == ["S256"]

    state = params["state"][0]
    nonce = params["nonce"][0]
    code_challenge = params["code_challenge"][0]

    # Verify transaction persisted and PKCE challenge matches stored verifier.
    assert len(store.transactions) == 1
    tx_entry = next(iter(store.transactions.values()))
    assert tx_entry["nonce"] == nonce
    assert compute_s256_challenge(tx_entry["code_verifier"]) == code_challenge

    # Verify transaction cookie flags (always SameSite=Lax, HttpOnly, Path=/, Max-Age, no Domain).
    tx_cookie_hdr = _cookie_header_for(res, tx_cookie_name(settings))
    lower = tx_cookie_hdr.lower()
    assert "httponly" in lower
    assert "samesite=lax" in lower
    assert "path=/" in lower
    assert f"max-age={settings.auth_transaction_ttl}" in lower
    assert "domain=" not in lower
    assert "secure" not in lower

    # Verify raw state/cookie token were stored only as hashes.
    tx_cookie_val = res.cookies.get(tx_cookie_name(settings))
    assert tx_cookie_val is not None
    assert (hash_token(state), hash_token(tx_cookie_val)) in store.transactions


def test_login_sets_secure_flag_for_https_deployment():
    settings = _auth_settings(
        public_origin="https://api.agrivibe.example.com",
        frontend_url="https://app.agrivibe.example.com",
        cookie_name="__Host-agrivibe_session",
        cookie_secure=True,
    )
    app, _store = _build_app(settings)
    client = TestClient(app)

    res = client.get("/auth/login", follow_redirects=False)

    assert res.status_code == 302
    tx_cookie_hdr = _cookie_header_for(res, "__Host-agrivibe_session_tx").lower()
    assert "secure" in tx_cookie_hdr
    assert "httponly" in tx_cookie_hdr
    assert "samesite=lax" in tx_cookie_hdr
    assert "path=/" in tx_cookie_hdr
    assert "domain=" not in tx_cookie_hdr


def test_auth_disabled_fails_safely_without_breaking_health():
    settings = _auth_settings(auth_enabled=False)
    app, _ = _build_app(settings)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/auth/login", follow_redirects=False).status_code == 503
    assert client.get("/auth/callback?code=abc&state=xyz", follow_redirects=False).status_code == 503
    assert client.get("/auth/me").status_code == 503
    assert client.post("/auth/logout", headers={"Origin": _FRONTEND_URL}).status_code == 503


# --- Callback tests ---


def _start_login(client: TestClient, settings: Settings) -> tuple[str, str, str]:
    res = client.get("/auth/login", follow_redirects=False)
    assert res.status_code == 302
    params = parse_qs(urlsplit(res.headers["location"]).query)
    state = params["state"][0]
    nonce = params["nonce"][0]
    tx_cookie = res.cookies.get(tx_cookie_name(settings))
    assert tx_cookie is not None
    return state, nonce, tx_cookie


def test_callback_success_creates_session_sets_cookie_clears_tx_cookie_and_redirects_to_frontend():
    settings = _auth_settings(cookie_same_site="strict")
    captured_token_request: dict[str, Any] = {}
    expected_nonce_box: list[str] = []

    def token_handler(request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode("utf-8"))
        captured_token_request["form"] = form
        id_token = _sign_id_token(
            sub="cognito-sub-farmer-777",
            nonce=expected_nonce_box[0],
            email="farmer@example.com",
        )
        return httpx.Response(200, json={"id_token": id_token, "token_type": "Bearer", "expires_in": 3600})

    app, store = _build_app(settings, token_handler=token_handler)
    assert store is not None
    client = TestClient(app)

    state, nonce, _tx_cookie = _start_login(client, settings)
    expected_nonce_box.append(nonce)
    stored_verifier = next(iter(store.transactions.values()))["code_verifier"]

    # Include untrusted open-redirect params; callback must ignore them and redirect strictly to auth_frontend_url.
    res = client.get(
        f"/auth/callback?code=auth-code-123&state={state}&next=https://evil.example.com&redirect=https://evil.example.com",
        follow_redirects=False,
    )

    assert res.status_code == 302
    assert res.headers["location"] == _FRONTEND_URL
    assert res.headers.get("cache-control") == "no-store"

    # Token exchange received exact authorization code and stored PKCE code_verifier.
    assert captured_token_request["form"]["code"] == ["auth-code-123"]
    assert captured_token_request["form"]["code_verifier"] == [stored_verifier]

    # Session persisted for verified Cognito sub.
    assert len(store.sessions) == 1
    session_hdr = _cookie_header_for(res, settings.auth_cookie_name).lower()
    assert "httponly" in session_hdr
    assert "samesite=strict" in session_hdr
    assert "path=/" in session_hdr
    assert f"max-age={settings.auth_session_max_age}" in session_hdr
    assert "domain=" not in session_hdr

    # Transaction cookie was cleared.
    tx_clear_hdr = _cookie_header_for(res, tx_cookie_name(settings)).lower()
    assert "max-age=0" in tx_clear_hdr
    assert "path=/" in tx_clear_hdr

    # Subsequent /auth/me succeeds with the issued session cookie.
    me_res = client.get("/auth/me")
    assert me_res.status_code == 200
    body = me_res.json()
    assert body["authenticated"] is True
    assert body["user_id"] == "cognito-sub-farmer-777"
    assert body["email"] == "farmer@example.com"
    assert "id_token" not in body
    assert "access_token" not in body


def test_callback_rejects_missing_or_mismatched_state_and_missing_or_invalid_tx_cookie():
    settings = _auth_settings()
    app, store = _build_app(settings)
    assert store is not None
    client = TestClient(app)

    state, _nonce, _tx_cookie = _start_login(client, settings)

    # Missing state
    r1 = client.get("/auth/callback?code=c1", follow_redirects=False)
    assert r1.status_code == 400
    assert "max-age=0" in _cookie_header_for(r1, tx_cookie_name(settings)).lower()

    # Mismatched state
    state2, _nonce2, _tx2 = _start_login(client, settings)
    r2 = client.get("/auth/callback?code=c1&state=wrong-state", follow_redirects=False)
    assert r2.status_code == 400

    # Missing transaction cookie
    bare_client = TestClient(app)
    r3 = bare_client.get(f"/auth/callback?code=c1&state={state2}", follow_redirects=False)
    assert r3.status_code == 400

    # Invalid transaction cookie
    bad_cookie_client = TestClient(app, cookies={tx_cookie_name(settings): "wrong-tx-cookie"})
    r4 = bad_cookie_client.get(f"/auth/callback?code=c1&state={state2}", follow_redirects=False)
    assert r4.status_code == 400

    assert len(store.sessions) == 0


def test_callback_rejects_expired_and_replayed_transactions():
    settings = _auth_settings()
    expected_nonce_box: list[str] = []

    def token_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"id_token": _sign_id_token(nonce=expected_nonce_box[0]), "token_type": "Bearer"},
        )

    app, store = _build_app(settings, token_handler=token_handler)
    assert store is not None
    client = TestClient(app)

    # Expired transaction
    state_exp, _nonce_exp, tx_cookie_exp = _start_login(client, settings)
    key_exp = (hash_token(state_exp), hash_token(tx_cookie_exp))
    store.transactions[key_exp]["expires_at"] = datetime.now(UTC) - timedelta(seconds=1)
    r_exp = client.get(f"/auth/callback?code=c1&state={state_exp}", follow_redirects=False)
    assert r_exp.status_code == 400
    assert len(store.sessions) == 0

    # Valid transaction consumed once, then replayed with same state + tx cookie
    state_ok, nonce_ok, tx_cookie_ok = _start_login(client, settings)
    expected_nonce_box.append(nonce_ok)
    r_first = client.get(f"/auth/callback?code=c2&state={state_ok}", follow_redirects=False)
    assert r_first.status_code == 302
    assert len(store.sessions) == 1

    replay_client = TestClient(app, cookies={tx_cookie_name(settings): tx_cookie_ok})
    r_replay = replay_client.get(f"/auth/callback?code=c2&state={state_ok}", follow_redirects=False)
    assert r_replay.status_code == 400
    assert len(store.sessions) == 1


def test_callback_handles_cognito_authorization_error_without_creating_session():
    settings = _auth_settings()
    app, store = _build_app(settings)
    assert store is not None
    client = TestClient(app)

    state, _nonce, _tx_cookie = _start_login(client, settings)
    res = client.get(
        f"/auth/callback?state={state}&error=access_denied&error_description=sensitive-detail",
        follow_redirects=False,
    )

    assert res.status_code == 400
    assert "sensitive-detail" not in res.text
    assert "max-age=0" in _cookie_header_for(res, tx_cookie_name(settings)).lower()
    assert len(store.sessions) == 0


def test_callback_rejects_failed_token_exchange_invalid_signature_and_invalid_nonce():
    settings = _auth_settings()
    mode = {"case": "exchange_fail"}

    def token_handler(_req: httpx.Request) -> httpx.Response:
        if mode["case"] == "exchange_fail":
            return httpx.Response(400, json={"error": "invalid_grant"})
        if mode["case"] == "bad_sig":
            return httpx.Response(
                200,
                json={"id_token": _sign_id_token(nonce=mode["nonce"], private_key=_WRONG_RSA_PRIVATE)},
            )
        if mode["case"] == "bad_nonce":
            return httpx.Response(
                200,
                json={"id_token": _sign_id_token(nonce="wrong-nonce-value")},
            )
        raise AssertionError("Unexpected case")

    app, store = _build_app(settings, token_handler=token_handler)
    assert store is not None
    client = TestClient(app)

    for case_name in ("exchange_fail", "bad_sig", "bad_nonce"):
        state, nonce, _tx = _start_login(client, settings)
        mode["case"] = case_name
        mode["nonce"] = nonce
        res = client.get(f"/auth/callback?code=code-{case_name}&state={state}", follow_redirects=False)
        assert res.status_code == 401
        assert "max-age=0" in _cookie_header_for(res, tx_cookie_name(settings)).lower()
        assert len(store.sessions) == 0


# --- Session (/auth/me) and Logout (/auth/logout) tests ---


def test_auth_me_handles_unauthenticated_expired_and_revoked_sessions():
    settings = _auth_settings()
    app, store = _build_app(settings)
    assert store is not None

    # Unauthenticated
    assert TestClient(app).get("/auth/me").status_code == 401

    # Expired session
    expired = _run_async(store.create_session(user_id="sub-exp", max_age_seconds=60))
    store.sessions[hash_token(expired.raw_token)]["session"] = AuthSession(
        session_id=expired.session.session_id,
        user_id="sub-exp",
        created_at=datetime.now(UTC) - timedelta(hours=2),
        expires_at=datetime.now(UTC) - timedelta(hours=1),
    )
    assert TestClient(app, cookies={settings.auth_cookie_name: expired.raw_token}).get("/auth/me").status_code == 401

    # Revoked session
    revoked = _run_async(store.create_session(user_id="sub-rev", max_age_seconds=3600))
    _run_async(store.revoke_session(revoked.raw_token))
    assert TestClient(app, cookies={settings.auth_cookie_name: revoked.raw_token}).get("/auth/me").status_code == 401


def test_logout_validates_origin_revokes_session_clears_cookie_and_is_idempotent():
    settings = _auth_settings(cookie_same_site="strict")
    app, store = _build_app(settings)
    assert store is not None
    created = _run_async(store.create_session(user_id="sub-logout-1", max_age_seconds=3600))
    client = TestClient(app, cookies={settings.auth_cookie_name: created.raw_token})

    # Missing Origin/Referer rejected with 403 and session remains active.
    assert client.post("/auth/logout").status_code == 403
    assert client.get("/auth/me").status_code == 200

    # Untrusted Origin rejected with 403 and session remains active.
    assert client.post("/auth/logout", headers={"Origin": "https://evil.example.com"}).status_code == 403
    assert client.get("/auth/me").status_code == 200

    # Untrusted Referer rejected with 403.
    assert client.post("/auth/logout", headers={"Referer": "https://evil.example.com/page"}).status_code == 403
    assert client.get("/auth/me").status_code == 200

    # Valid Origin revokes session and clears session cookie with matching attributes.
    res = client.post("/auth/logout", headers={"Origin": _FRONTEND_URL})
    assert res.status_code == 200
    assert res.json() == {"authenticated": False}
    clear_hdr = _cookie_header_for(res, settings.auth_cookie_name).lower()
    assert "max-age=0" in clear_hdr
    assert "httponly" in clear_hdr
    assert "samesite=strict" in clear_hdr
    assert "path=/" in clear_hdr
    assert "domain=" not in clear_hdr

    # Session is revoked in store.
    assert _run_async(store.get_session(created.raw_token)) is None

    # Repeated logout (with valid Referer and no active session) succeeds idempotently.
    res2 = client.post("/auth/logout", headers={"Referer": f"{_FRONTEND_URL}/chat"})
    assert res2.status_code == 200
    assert res2.json() == {"authenticated": False}


def test_logout_html_form_post_revokes_session_clears_browser_cookie_and_redirects_303():
    settings = _auth_settings(
        public_origin="https://agrivibe.example.com",
        frontend_url="https://agrivibe.example.com",
        cookie_name="__Host-agrivibe_session",
        cookie_secure=True,
        cookie_same_site="lax",
    )
    app, store = _build_app(settings)
    assert store is not None
    created = _run_async(store.create_session(user_id="sub-html-logout", max_age_seconds=3600))
    client = TestClient(app, cookies={"__Host-agrivibe_session": created.raw_token})

    # Missing Origin on HTML form POST is still rejected with 403 and does not revoke session.
    denied = client.post("/auth/logout", headers={"Accept": "text/html"}, follow_redirects=False)
    assert denied.status_code == 403
    assert _run_async(store.get_session(created.raw_token)) is not None

    # Browser top-level POST form with trusted Origin revokes session, expires cookie, and 303-redirects.
    res = client.post(
        "/auth/logout",
        headers={
            "Origin": "https://agrivibe.example.com",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
        follow_redirects=False,
    )
    assert res.status_code == 303
    assert res.headers["location"] == "https://agrivibe.example.com"
    assert res.headers.get("cache-control") == "no-store"

    clear_hdr = _cookie_header_for(res, "__Host-agrivibe_session").lower()
    assert "max-age=0" in clear_hdr
    assert "httponly" in clear_hdr
    assert "secure" in clear_hdr
    assert "samesite=lax" in clear_hdr
    assert "path=/" in clear_hdr
    assert "domain=" not in clear_hdr
    assert created.raw_token not in clear_hdr

    assert _run_async(store.get_session(created.raw_token)) is None

    # Repeated HTML form logout remains idempotent (303 + matching cookie expiration).
    res_repeat = client.post(
        "/auth/logout",
        headers={
            "Origin": "https://agrivibe.example.com",
            "Accept": "text/html",
        },
        follow_redirects=False,
    )
    assert res_repeat.status_code == 303
    assert res_repeat.headers["location"] == "https://agrivibe.example.com"
    repeat_hdr = _cookie_header_for(res_repeat, "__Host-agrivibe_session").lower()
    assert "max-age=0" in repeat_hdr
    assert "httponly" in repeat_hdr
    assert "secure" in repeat_hdr
    assert "samesite=lax" in repeat_hdr
    assert "path=/" in repeat_hdr
    assert "domain=" not in repeat_hdr


def _run_async(coro):
    import asyncio

    return asyncio.run(coro)
