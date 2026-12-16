"""Focused Step 2 tests for Phase 3.2b.7: Gradio authentication UI, handlers, and isolation."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import gradio as gr
import httpx

import app as frontend_app
import settings
from api import client
from api.client import AgriVibeClient
from contracts import page
from handlers import auth as auth_handlers
from handlers import chat as chat_handlers


def _fake_request(
    *,
    cookies: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    query_params: dict[str, str] | None = None,
):
    return SimpleNamespace(
        cookies=cookies if cookies is not None else {},
        headers=headers if headers is not None else {},
        query_params=query_params if query_params is not None else {},
    )


def _chat_reply(message: str, thread_id: str = "t-auth-1") -> dict:
    return {
        "message": message,
        "answer": f"Answer to {message}",
        "tools_called": [],
        "requirements": None,
        "findings": {},
        "seconds": 0.2,
        "trace_id": None,
        "thread_id": thread_id,
    }


def _me_payload(user_id: str, session_id: str = "sess-secret-uuid-9999") -> dict:
    return {
        "authenticated": True,
        "user_id": user_id,
        "session_id": session_id,
        "expires_at": "2026-12-16T22:00:00+00:00",
    }


# --- Cookie extraction ---


def test_extract_session_cookie_selects_only_configured_cookie(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_COOKIE_NAME", "agrivibe_session")

    req_from_dict = _fake_request(cookies={"agrivibe_session": "tok-123", "other_cookie": "ignore-me"})
    assert auth_handlers.extract_session_cookie(req_from_dict) == "agrivibe_session=tok-123"

    req_from_hdr = _fake_request(
        cookies={},
        headers={"cookie": "unrelated=abc; agrivibe_session=tok-456; tracking=xyz"},
    )
    assert auth_handlers.extract_session_cookie(req_from_hdr) == "agrivibe_session=tok-456"

    assert auth_handlers.extract_session_cookie(_fake_request(cookies={"other": "x"})) is None
    assert auth_handlers.extract_session_cookie(None) is None


# --- Unauthenticated, authenticated, and expired UI states ---


def test_load_authenticated_page_shows_login_panel_when_unauthenticated(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        raise AssertionError(f"Should not call {req.url.path} without session cookie")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    (
        alert,
        auth_gate,
        auth_prompt,
        chat_area,
        new_btn,
        sign_out,
        farmer_badge,
        chat_msgs,
        tid,
        turns,
        _top,
        _threads,
    ) = auth_handlers.load_authenticated_page(_fake_request())

    assert alert.visible is False
    assert auth_gate.visible is True
    assert "Sign in to AgriVibe" in auth_prompt.value
    assert chat_area.visible is False
    assert new_btn.visible is False
    assert sign_out.visible is False
    assert "Not signed in" in farmer_badge.value
    assert chat_msgs == [] and tid is None and turns == []


def test_load_authenticated_page_shows_chat_and_verified_identity_without_leaking_secrets(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "lesson2")

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/auth/me":
            assert req.headers.get("cookie") == "agrivibe_session=raw-secret-cookie-abc"
            return httpx.Response(200, json=_me_payload("cognito-sub-alice", session_id="secret-sess-id-123"))
        raise AssertionError(f"Unexpected path: {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    (
        alert,
        auth_gate,
        _auth_prompt,
        chat_area,
        new_btn,
        sign_out,
        farmer_badge,
        _chat_msgs,
        _tid,
        _turns,
        _top,
        _threads,
    ) = auth_handlers.load_authenticated_page(_fake_request(cookies={"agrivibe_session": "raw-secret-cookie-abc"}))

    assert alert.visible is False
    assert auth_gate.visible is False
    assert chat_area.visible is True
    assert new_btn.visible is True
    assert sign_out.visible is True
    assert "cognito-sub-alice" in farmer_badge.value
    assert "raw-secret-cookie-abc" not in farmer_badge.value
    assert "secret-sess-id-123" not in farmer_badge.value


def test_load_authenticated_page_returns_expired_prompt_on_401(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/auth/me":
            return httpx.Response(401, json={"detail": "Authentication required."})
        raise AssertionError(f"Unexpected path: {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    _, auth_gate, auth_prompt, chat_area, _, sign_out, farmer_badge, *_ = auth_handlers.load_authenticated_page(
        _fake_request(cookies={"agrivibe_session": "expired-cookie-xyz"})
    )

    assert auth_gate.visible is True
    assert "expired" in auth_prompt.value.lower()
    assert "expired-cookie-xyz" not in auth_prompt.value
    assert chat_area.visible is False
    assert sign_out.visible is False
    assert "Not signed in" in farmer_badge.value


# --- Chat 401/403 handling, no secret logging, and login URL ---


def test_answer_authenticated_handles_401_and_403_and_never_logs_cookie_or_static_farmer_id(monkeypatch, caplog):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "lesson2")
    mode = {"status": 200}

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/chat"
        body = json.loads(req.content.decode("utf-8"))
        assert "user_id" not in body
        if mode["status"] == 401:
            return httpx.Response(401, json={"detail": "Authentication required."})
        if mode["status"] == 403:
            return httpx.Response(403, json={"detail": "Access to this conversation thread is forbidden."})
        return httpx.Response(200, json=_chat_reply(body["message"], thread_id="t-alice-1"))

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    req = _fake_request(cookies={"agrivibe_session": "super-secret-alice-cookie"})

    # 200 OK
    caplog.clear()
    with caplog.at_level("INFO", logger="agrivibe.ui"):
        res_ok = auth_handlers.answer_authenticated("How is my paddy?", None, [], request=req)
    assert res_ok[7] == "t-alice-1"
    assert "super-secret-alice-cookie" not in caplog.text
    assert settings.FARMER_ID not in caplog.text

    # 403 Forbidden (keeps user signed in, shows permission message, drops contested thread_id)
    mode["status"] = 403
    res_403 = auth_handlers.answer_authenticated("Foreign thread", "bob-thread", [], request=req)
    assert res_403[7] is None
    assert "permission" in res_403[6][-1]["content"].lower()

    # 401 Expired session mid-chat -> returns user to sign-in panel and clears state
    mode["status"] = 401
    res_401 = auth_handlers.answer_authenticated("After expiry", "t-alice-1", [], request=req)
    auth_gate, auth_prompt, chat_area, new_btn, sign_out, farmer_badge, chat_msgs, tid, turns, _, _ = res_401
    assert auth_gate.visible is True
    assert "expired" in auth_prompt.value.lower()
    assert chat_area.visible is False
    assert new_btn.visible is False
    assert sign_out.visible is False
    assert "Not signed in" in farmer_badge.value
    assert chat_msgs == [] and tid is None and turns == []


# --- Logout Origin forwarding & missing Origin handling ---


def test_logout_forwards_actual_browser_origin_and_handles_missing_origin_safely(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    seen_headers: list[dict[str, str]] = []
    warnings: list[str] = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: warnings.append(msg))

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/auth/logout"
        seen_headers.append(dict(req.headers))
        if req.headers.get("origin") != "http://localhost:7860":
            return httpx.Response(403, json={"detail": "Invalid request origin."})
        return httpx.Response(200, json={"authenticated": False})

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    # Missing Origin: handler must NOT forge Origin; backend returns 403; warning shown.
    res_no_origin = auth_handlers.logout(_fake_request(cookies={"agrivibe_session": "tok-1"}, headers={}))
    assert "origin" not in seen_headers[0]
    assert len(warnings) == 1
    assert res_no_origin[1] == gr.skip()

    # Valid browser Origin forwarded verbatim -> signed out cleanly.
    res_ok = auth_handlers.logout(
        _fake_request(
            cookies={"agrivibe_session": "tok-1"},
            headers={"origin": "http://localhost:7860"},
        )
    )
    assert seen_headers[1].get("origin") == "http://localhost:7860"
    assert seen_headers[1].get("cookie") == "agrivibe_session=tok-1"
    assert res_ok[1].visible is True  # auth_gate visible
    assert res_ok[3].visible is False  # chat_area hidden
    assert res_ok[5].visible is False  # sign_out hidden
    assert "signed out" in res_ok[2].value.lower()


# --- Two users sharing one Gradio process ---


def test_two_users_sharing_same_gradio_process_stay_isolated(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "lesson2")
    barrier = threading.Barrier(2)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        cookie = req.headers.get("cookie")
        if req.url.path == "/auth/me":
            barrier.wait(timeout=5)
            if cookie == "agrivibe_session=alice-tok":
                return httpx.Response(200, json=_me_payload("cognito-sub-alice"))
            if cookie == "agrivibe_session=bob-tok":
                return httpx.Response(200, json=_me_payload("cognito-sub-bob"))
        return httpx.Response(401, json={"detail": "Authentication required."})

    shared = AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True)
    monkeypatch.setattr(client, "agrivibe", shared)

    req_alice = _fake_request(cookies={"agrivibe_session": "alice-tok"})
    req_bob = _fake_request(cookies={"agrivibe_session": "bob-tok"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(auth_handlers.load_authenticated_page, req_alice)
        fut_b = pool.submit(auth_handlers.load_authenticated_page, req_bob)
        res_a = fut_a.result()
        res_b = fut_b.result()

    assert "cognito-sub-alice" in res_a[6].value
    assert "cognito-sub-bob" not in res_a[6].value
    assert "cognito-sub-bob" in res_b[6].value
    assert "cognito-sub-alice" not in res_b[6].value
    assert len(shared.http.cookies) == 0


# --- Dev mode (AUTH_ENABLED=false) & login URL ---


def test_dev_mode_keeps_auth_gate_hidden_and_chat_area_visible():
    # Default test environment has AUTH_ENABLED=False.
    assert settings.AUTH_ENABLED is False
    assert frontend_app.auth_gate.visible is False
    assert frontend_app.chat_area.visible is True
    assert frontend_app.sign_out.visible is False
    assert page.login_url("http://localhost:8000") == "http://localhost:8000/auth/login"
    assert page.login_url("https://agrivibe.example.com/") == "https://agrivibe.example.com/auth/login"
    assert page.logout_url("http://localhost:8000") == "http://localhost:8000/auth/logout"
    assert page.logout_url("https://agrivibe.example.com/") == "https://agrivibe.example.com/auth/logout"


def test_submit_logout_form_posts_directly_to_public_logout_url_without_cookie_access():
    js = frontend_app.submit_logout_form("http://localhost:8000/auth/logout")
    assert 'form.method = "POST"' in js
    assert '"http://localhost:8000/auth/logout"' in js
    assert "document.cookie" not in js


def test_compose_wires_frontend_auth_env_vars_safely():
    from pathlib import Path

    compose_path = Path(__file__).resolve().parents[2] / "compose.yaml"
    text = compose_path.read_text(encoding="utf-8")
    frontend_section = text.split("  frontend:", 1)[1]
    assert "AUTH_ENABLED: ${AUTH_ENABLED:-false}" in frontend_section
    assert "AUTH_COOKIE_NAME: ${AUTH_COOKIE_NAME:-agrivibe_session}" in frontend_section
    assert "AGRIVIBE_PUBLIC_API: ${AGRIVIBE_PUBLIC_API:-${AUTH_PUBLIC_ORIGIN:-}}" in frontend_section
    assert "http://localhost:8000" not in frontend_section
    assert "AGRIVIBE_PUBLIC_API: http://backend" not in frontend_section
