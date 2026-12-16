"""Focused Step 1 tests for Phase 3.2b.7: frontend auth settings, models, and cookie-safe AgriVibeClient."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

import settings
from api.client import AccessForbidden, AgriVibeClient, AuthenticationRequired
from api.models import AuthSessionInfo


def _chat_reply_payload(message: str, thread_id: str = "t-1") -> dict:
    return {
        "message": message,
        "answer": f"Reply to: {message}",
        "tools_called": [],
        "requirements": None,
        "findings": {},
        "seconds": 0.1,
        "trace_id": None,
        "thread_id": thread_id,
    }


def _me_payload(user_id: str) -> dict:
    return {
        "authenticated": True,
        "user_id": user_id,
        "session_id": "11111111-2222-3333-4444-555555555555",
        "expires_at": "2026-12-16T22:00:00+00:00",
    }


# --- Per-request cookie forwarding & Set-Cookie isolation ---


def test_explicit_per_request_cookie_forwarding_and_no_jar_persistence():
    seen_cookies: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_cookies.append(request.headers.get("cookie"))
        # Simulate backend sending Set-Cookie on every response; shared client MUST NOT store it.
        resp_headers = {"Set-Cookie": "agrivibe_session=server-set-secret; Path=/; HttpOnly"}
        if request.url.path == "/auth/me":
            return httpx.Response(200, headers=resp_headers, json=_me_payload("cognito-sub-alice"))
        if request.url.path == "/chat":
            return httpx.Response(200, headers=resp_headers, json=_chat_reply_payload("Hi"))
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True)

    info = client.auth_me(cookie_header="agrivibe_session=alice-cookie")
    assert isinstance(info, AuthSessionInfo)
    assert info.user_id == "cognito-sub-alice"
    assert len(client.http.cookies) == 0

    # A subsequent unauthenticated call must NOT inherit Alice's cookie or server Set-Cookie.
    client.chat("Hi", cookie_header=None)
    assert seen_cookies == ["agrivibe_session=alice-cookie", None]
    assert len(client.http.cookies) == 0


def test_concurrent_two_user_requests_remain_strictly_isolated_on_shared_client():
    barrier = threading.Barrier(2)

    def handler(request: httpx.Request) -> httpx.Response:
        cookie = request.headers.get("cookie")
        # Force both users to be in-flight simultaneously through the same AgriVibeClient.
        barrier.wait(timeout=5)
        if cookie == "agrivibe_session=alice-token":
            return httpx.Response(
                200,
                headers={"Set-Cookie": "agrivibe_session=alice-refreshed; Path=/; HttpOnly"},
                json=_me_payload("cognito-sub-alice"),
            )
        if cookie == "agrivibe_session=bob-token":
            return httpx.Response(
                200,
                headers={"Set-Cookie": "agrivibe_session=bob-refreshed; Path=/; HttpOnly"},
                json=_me_payload("cognito-sub-bob"),
            )
        return httpx.Response(401, json={"detail": "Authentication required."})

    shared_client = AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(shared_client.auth_me, cookie_header="agrivibe_session=alice-token")
        fut_b = pool.submit(shared_client.auth_me, cookie_header="agrivibe_session=bob-token")
        res_a = fut_a.result()
        res_b = fut_b.result()

    assert res_a.user_id == "cognito-sub-alice"
    assert res_b.user_id == "cognito-sub-bob"
    assert len(shared_client.http.cookies) == 0


# --- Authenticated chat omits user_id vs AUTH_ENABLED=false compatibility ---


def test_authenticated_chat_omits_frontend_user_id_even_if_lesson2_id_configured():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_chat_reply_payload("Check Minneriya"))

    client = AgriVibeClient(
        "http://backend:8000",
        transport=httpx.MockTransport(handler),
        lesson2_user_id="farmer-001",
        auth_enabled=True,
    )

    client.chat("Check Minneriya", thread_id="t-auth", cookie_header="agrivibe_session=tok-1")

    assert captured_bodies == [{"message": "Check Minneriya", "thread_id": "t-auth"}]
    assert "user_id" not in captured_bodies[0]


def test_auth_disabled_mode_preserves_lesson2_user_id_and_fullstack_behavior():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_chat_reply_payload("Hello"))

    lesson2_client = AgriVibeClient(
        "http://backend:8000",
        transport=httpx.MockTransport(handler),
        lesson2_user_id="farmer-001",
        auth_enabled=False,
    )
    lesson2_client.chat("Hello", thread_id=None)

    fullstack_client = AgriVibeClient(
        "http://backend:8000",
        transport=httpx.MockTransport(handler),
        lesson2_user_id=None,
        auth_enabled=False,
    )
    fullstack_client.chat("Hello", thread_id=None)

    assert captured_bodies[0] == {"message": "Hello", "thread_id": None, "user_id": "farmer-001"}
    assert captured_bodies[1] == {"message": "Hello", "thread_id": None}


# --- Logout Origin forwarding & 401/403 handling ---


def test_logout_forwards_actual_browser_origin_and_never_manufactures_one():
    captured_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/auth/logout"
        captured_headers.append(dict(request.headers))
        return httpx.Response(
            200,
            headers={"Set-Cookie": "agrivibe_session=; Max-Age=0; Path=/; HttpOnly"},
            json={"authenticated": False},
        )

    client = AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True)

    # With explicit browser Origin
    client.auth_logout(cookie_header="agrivibe_session=tok-1", origin="http://localhost:7860")
    assert captured_headers[0].get("origin") == "http://localhost:7860"
    assert captured_headers[0].get("cookie") == "agrivibe_session=tok-1"

    # Without Origin/Referer: client must NOT manufacture or hardcode an Origin header
    client.auth_logout(cookie_header="agrivibe_session=tok-1")
    assert "origin" not in captured_headers[1]
    assert "referer" not in captured_headers[1]
    assert len(client.http.cookies) == 0


def test_401_and_403_raise_sanitized_auth_exceptions_without_leaking_cookie():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/me":
            return httpx.Response(401, json={"detail": "Authentication required."})
        return httpx.Response(403, json={"detail": "Forbidden"})

    client = AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True)
    secret_cookie = "agrivibe_session=super-secret-cookie-value"

    with pytest.raises(AuthenticationRequired) as exc_401:
        client.auth_me(cookie_header=secret_cookie)
    assert "super-secret-cookie-value" not in str(exc_401.value)

    with pytest.raises(AccessForbidden) as exc_403:
        client.chat("Hi", thread_id="other-thread", cookie_header=secret_cookie)
    assert "super-secret-cookie-value" not in str(exc_403.value)


# --- Settings validation for AUTH_ENABLED=true ---


@pytest.mark.parametrize(
    "valid_url, expected",
    [
        ("http://localhost:8000", "http://localhost:8000"),
        ("http://localhost:8000/", "http://localhost:8000"),
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("https://agrivibe.example.com", "https://agrivibe.example.com"),
        ("https://api.agrivibe.example.com:8443", "https://api.agrivibe.example.com:8443"),
    ],
)
def test_validate_public_api_url_accepts_valid_browser_accessible_urls(valid_url, expected):
    assert settings.validate_public_api_url(valid_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "   ",
        "http://backend:8000",
        "https://backend:8000",
        "http://api.agrivibe.example.com",
        "http://user:pass@localhost:8000",
        "http://localhost:8000/auth",
        "http://localhost:8000?next=1",
        "http://localhost:8000#frag",
        "http://localhost:",
        "ftp://localhost:8000",
    ],
)
def test_validate_public_api_url_rejects_missing_internal_docker_or_malformed_urls(bad_url):
    with pytest.raises(ValueError):
        settings.validate_public_api_url(bad_url)


@pytest.mark.parametrize("bad_cookie_name", ["", "   ", "bad name", "bad;name", "bad=name"])
def test_validate_cookie_name_rejects_invalid_tokens(bad_cookie_name):
    with pytest.raises(ValueError):
        settings.validate_cookie_name(bad_cookie_name)


def test_settings_module_startup_validation_for_auth_enabled_and_disabled(monkeypatch):
    import importlib

    # 1. AUTH_ENABLED=true with missing AGRIVIBE_PUBLIC_API fails startup.
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AGRIVIBE_PUBLIC_API", "")
    with pytest.raises(ValueError, match="AGRIVIBE_PUBLIC_API"):
        importlib.reload(settings)

    # 2. AUTH_ENABLED=true with internal Docker hostname fails startup.
    monkeypatch.setenv("AGRIVIBE_PUBLIC_API", "http://backend:8000")
    with pytest.raises(ValueError, match="internal Docker"):
        importlib.reload(settings)

    # 3. AUTH_ENABLED=true with explicit local dev URL succeeds.
    monkeypatch.setenv("AGRIVIBE_PUBLIC_API", "http://localhost:8000")
    importlib.reload(settings)
    assert settings.AUTH_ENABLED is True
    assert settings.PUBLIC_API == "http://localhost:8000"

    # 4. AUTH_ENABLED=true with explicit production HTTPS URL succeeds.
    monkeypatch.setenv("AGRIVIBE_PUBLIC_API", "https://agrivibe.example.com")
    importlib.reload(settings)
    assert settings.PUBLIC_API == "https://agrivibe.example.com"

    # 5. AUTH_ENABLED=false with empty AGRIVIBE_PUBLIC_API succeeds (dev compatibility).
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("AGRIVIBE_PUBLIC_API", "")
    importlib.reload(settings)
    assert settings.AUTH_ENABLED is False
    assert settings.PUBLIC_API is None
