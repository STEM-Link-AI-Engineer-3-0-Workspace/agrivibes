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


def _me_payload(
    user_id: str,
    session_id: str = "sess-secret-uuid-9999",
    email: str | None = None,
) -> dict:
    return {
        "authenticated": True,
        "user_id": user_id,
        "email": email,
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
        threads_html,
    ) = auth_handlers.load_authenticated_page(_fake_request())

    assert alert.visible is False
    assert auth_gate.visible is True
    assert "Sign in to AgriVibe" in auth_prompt.value
    assert chat_area.visible is False
    assert new_btn.visible is False
    assert sign_out.visible is False
    assert "Not signed in" in farmer_badge.value
    assert chat_msgs == [] and tid is None and turns == []
    assert threads_html.visible is False


def test_load_authenticated_page_shows_chat_and_verified_identity_without_leaking_secrets(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "lesson2")

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/auth/me":
            assert req.headers.get("cookie") == "agrivibe_session=raw-secret-cookie-abc"
            return httpx.Response(
                200,
                json=_me_payload(
                    "cognito-sub-alice",
                    session_id="secret-sess-id-123",
                    email="alice@example.com",
                ),
            )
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
        threads_html,
    ) = auth_handlers.load_authenticated_page(_fake_request(cookies={"agrivibe_session": "raw-secret-cookie-abc"}))

    assert alert.visible is False
    assert auth_gate.visible is False
    assert chat_area.visible is True
    assert new_btn.visible is True
    assert sign_out.visible is True
    assert threads_html.visible is False
    assert "alice@example.com" in farmer_badge.value
    assert "cognito-sub-alice" not in farmer_badge.value
    assert "raw-secret-cookie-abc" not in farmer_badge.value
    assert "secret-sess-id-123" not in farmer_badge.value


def test_load_authenticated_page_falls_back_to_signed_in_when_email_missing_never_exposing_user_id(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "lesson2")

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/auth/me":
            return httpx.Response(200, json=_me_payload("cognito-sub-internal-only", email=None))
        raise AssertionError(f"Unexpected path: {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    res = auth_handlers.load_authenticated_page(_fake_request(cookies={"agrivibe_session": "tok-no-email"}))
    farmer_badge = res[6]
    assert farmer_badge.value == "**Signed in**"
    assert "cognito-sub-internal-only" not in farmer_badge.value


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
    (
        auth_gate,
        auth_prompt,
        chat_area,
        new_btn,
        sign_out,
        farmer_badge,
        chat_msgs,
        tid,
        turns,
        _,
        threads_html,
    ) = res_401
    assert auth_gate.visible is True
    assert "expired" in auth_prompt.value.lower()
    assert chat_area.visible is False
    assert new_btn.visible is False
    assert sign_out.visible is False
    assert "Not signed in" in farmer_badge.value
    assert chat_msgs == [] and tid is None and turns == []
    assert threads_html.visible is False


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
                return httpx.Response(200, json=_me_payload("cognito-sub-alice", email="alice@example.com"))
            if cookie == "agrivibe_session=bob-tok":
                return httpx.Response(200, json=_me_payload("cognito-sub-bob", email="bob@example.com"))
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

    assert "alice@example.com" in res_a[6].value
    assert "bob@example.com" not in res_a[6].value
    assert "cognito-sub-alice" not in res_a[6].value
    assert "bob@example.com" in res_b[6].value
    assert "alice@example.com" not in res_b[6].value
    assert "cognito-sub-bob" not in res_b[6].value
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
    assert "AGRIVIBE_BACKEND_MODE: ${AGRIVIBE_BACKEND_MODE:-fullstack}" in frontend_section
    assert "AGRIVIBE_BACKEND_MODE: lesson2" not in frontend_section
    assert "AUTH_ENABLED: ${AUTH_ENABLED:-false}" in frontend_section
    assert "AUTH_COOKIE_NAME: ${AUTH_COOKIE_NAME:-agrivibe_session}" in frontend_section
    assert "AGRIVIBE_PUBLIC_API: ${AGRIVIBE_PUBLIC_API:-${AUTH_PUBLIC_ORIGIN:-}}" in frontend_section
    assert "http://localhost:8000" not in frontend_section
    assert "AGRIVIBE_PUBLIC_API: http://backend" not in frontend_section


def test_frontend_dockerfile_and_settings_default_to_fullstack_with_lesson2_override(monkeypatch):
    import importlib
    from pathlib import Path

    dockerfile_path = Path(__file__).resolve().parents[1] / "Dockerfile"
    dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
    assert "AGRIVIBE_BACKEND_MODE=fullstack" in dockerfile_text
    assert "AGRIVIBE_BACKEND_MODE=lesson2" not in dockerfile_text

    # Unset AGRIVIBE_BACKEND_MODE defaults to fullstack.
    monkeypatch.delenv("AGRIVIBE_BACKEND_MODE", raising=False)
    monkeypatch.setenv("AUTH_ENABLED", "false")
    importlib.reload(settings)
    assert settings.BACKEND_MODE == "fullstack"

    # Explicit lesson2 override remains supported for backward compatibility.
    monkeypatch.setenv("AGRIVIBE_BACKEND_MODE", "lesson2")
    importlib.reload(settings)
    assert settings.BACKEND_MODE == "lesson2"

    # Restore fullstack default after test.
    monkeypatch.delenv("AGRIVIBE_BACKEND_MODE", raising=False)
    importlib.reload(settings)
    assert settings.BACKEND_MODE == "fullstack"


# --- Phase 4.4.4.2: Authenticated thread management (list, open, switch, new, delete, expiry, refresh) ---


def _thread_summary(thread_id: str, title: str, updated_at: str = "2026-12-17T10:00:00Z", turns: int = 1) -> dict:
    return {
        "thread_id": thread_id,
        "title": title,
        "updated_at": updated_at,
        "turns": turns,
    }


def _thread_detail(thread_id: str, title: str, message: str, answer: str) -> dict:
    return {
        "thread_id": thread_id,
        "title": title,
        "updated_at": "2026-12-17T10:00:00Z",
        "turns": 1,
        "history": [
            {
                "message": message,
                "answer": answer,
                "tools_called": [],
                "requirements": None,
                "findings": {},
                "seconds": 0.0,
                "trace_id": None,
            }
        ],
    }


def test_authenticated_fullstack_load_shows_sidebar_and_delete_button_and_reopens_url_thread(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "fullstack")

    threads_data = [
        _thread_summary("t-newest", "Fertilizer advice", "2026-12-17T12:00:00Z", turns=2),
        _thread_summary("t-older", "Paddy sowing", "2026-12-16T08:00:00Z", turns=1),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        assert req.headers.get("cookie") == "agrivibe_session=alice-tok"
        if req.url.path == "/auth/me":
            return httpx.Response(200, json=_me_payload("cognito-sub-alice"))
        if req.url.path == "/threads":
            return httpx.Response(200, json=threads_data)
        if req.url.path == "/threads/t-newest":
            return httpx.Response(
                200,
                json=_thread_detail("t-newest", "Fertilizer advice", "When to apply urea?", "Apply at tillering."),
            )
        if req.url.path == "/threads/t-deleted":
            return httpx.Response(404, json={"detail": "Conversation not found."})
        raise AssertionError(f"Unexpected path: {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    # 1. Plain load: sidebar visible, newest-first items with per-item delete buttons, no active thread
    res_plain = auth_handlers.load_authenticated_page(
        _fake_request(cookies={"agrivibe_session": "alice-tok"})
    )
    assert res_plain[8] is None  # thread_id
    threads_html = res_plain[11]
    assert threads_html.visible is True
    assert threads_html.value.index("Fertilizer advice") < threads_html.value.index("Paddy sowing")
    assert 'data-action="delete" data-thread-id="t-newest"' in threads_html.value
    assert 'data-action="delete" data-thread-id="t-older"' in threads_html.value
    assert "is-active" not in threads_html.value

    # 2. Refresh with existing ?thread=t-newest: reopens saved thread and highlights it as active
    res_reopen = auth_handlers.load_authenticated_page(
        _fake_request(cookies={"agrivibe_session": "alice-tok"}, query_params={"thread": "t-newest"})
    )
    assert res_reopen[8] == "t-newest"
    assert res_reopen[7][0]["content"] == "When to apply urea?"
    assert res_reopen[7][-1]["content"] == "Apply at tillering."
    assert res_reopen[11].visible is True
    assert 'class="app-thread-item is-active" data-thread-id="t-newest"' in res_reopen[11].value

    # 3. Refresh with deleted ?thread=t-deleted: falls back to fresh while keeping sidebar visible
    res_fallback = auth_handlers.load_authenticated_page(
        _fake_request(cookies={"agrivibe_session": "alice-tok"}, query_params={"thread": "t-deleted"})
    )
    assert res_fallback[8] is None
    assert res_fallback[7] == []
    assert res_fallback[11].visible is True
    assert "is-active" not in res_fallback[11].value


def test_authenticated_open_switch_and_new_chat_handlers(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "fullstack")

    threads_data = [
        _thread_summary("t-a", "Chat A"),
        _thread_summary("t-b", "Chat B"),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("cookie") == "agrivibe_session=alice-tok"
        if req.url.path == "/threads":
            return httpx.Response(200, json=threads_data)
        if req.url.path == "/threads/t-a":
            return httpx.Response(200, json=_thread_detail("t-a", "Chat A", "Hello A", "Reply A"))
        if req.url.path == "/threads/t-b":
            return httpx.Response(200, json=_thread_detail("t-b", "Chat B", "Hello B", "Reply B"))
        raise AssertionError(f"Unexpected path: {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )
    req = _fake_request(cookies={"agrivibe_session": "alice-tok"})

    # Open thread A
    res_a = auth_handlers.open_thread_authenticated("t-a", request=req)
    assert res_a[7] == "t-a"
    assert res_a[6][0]["content"] == "Hello A"
    assert res_a[10].visible is True
    assert 'class="app-thread-item is-active" data-thread-id="t-a"' in res_a[10].value

    # Switch to thread B
    res_b = auth_handlers.open_thread_authenticated("t-b", request=req)
    assert res_b[7] == "t-b"
    assert res_b[6][0]["content"] == "Hello B"
    assert res_b[10].visible is True
    assert 'class="app-thread-item is-active" data-thread-id="t-b"' in res_b[10].value

    # Start a new chat: preserves previous conversations in sidebar history
    res_new = auth_handlers.fresh_authenticated(request=req)
    assert res_new[6] == []
    assert res_new[7] is None
    assert res_new[8] == []
    assert res_new[10].visible is True
    assert "Chat A" in res_new[10].value and "Chat B" in res_new[10].value
    assert "is-active" not in res_new[10].value


def test_authenticated_delete_forwards_origin_handles_active_and_inactive_and_never_touches_memory(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "fullstack")
    warnings: list[str] = []
    infos: list[str] = []
    seen_delete_headers: list[dict[str, str]] = []
    seen_paths: list[str] = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(gr, "Info", lambda msg, *a, **k: infos.append(msg))

    state = {"delete_status": 204, "threads": [_thread_summary("t-keep", "Remaining chat")]}

    def handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(f"{req.method} {req.url.path}")
        if req.method == "DELETE":
            assert not req.url.path.startswith("/memory/"), "Deleting a thread must never delete farmer memory"
            seen_delete_headers.append(dict(req.headers))
            if state["delete_status"] == 204:
                return httpx.Response(204)
            return httpx.Response(state["delete_status"], json={"detail": "Delete error"})
        if req.method == "GET" and req.url.path == "/threads":
            return httpx.Response(200, json=state["threads"])
        raise AssertionError(f"Unexpected {req.method} {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )

    req_with_origin = _fake_request(
        cookies={"agrivibe_session": "alice-tok"},
        headers={"origin": "http://localhost:7860", "referer": "http://localhost:7860/?thread=t-del"},
    )

    # 1. Deleting active thread forwards Cookie, Origin, Referer and starts a new chat
    res_ok = auth_handlers.delete_thread_authenticated("t-del", "t-del", request=req_with_origin)
    assert seen_delete_headers[0].get("cookie") == "agrivibe_session=alice-tok"
    assert seen_delete_headers[0].get("origin") == "http://localhost:7860"
    assert seen_delete_headers[0].get("referer") == "http://localhost:7860/?thread=t-del"
    assert res_ok[6] == [] and res_ok[7] is None and res_ok[8] == []
    assert "Remaining chat" in res_ok[10].value
    assert len(infos) == 1

    # 2. Deleting an INACTIVE thread keeps the active chat open and refreshes only the sidebar
    res_inactive = auth_handlers.delete_thread_authenticated("t-other", "t-keep", request=req_with_origin)
    assert res_inactive[6] == gr.skip() and res_inactive[7] == gr.skip() and res_inactive[8] == gr.skip()
    assert 'class="app-thread-item is-active" data-thread-id="t-keep"' in res_inactive[10].value

    # 3. Missing Origin: never manufactures Origin; 403 surfaces warning and leaves chat intact
    state["delete_status"] = 403
    res_403 = auth_handlers.delete_thread_authenticated(
        "t-keep",
        "t-keep",
        request=_fake_request(cookies={"agrivibe_session": "alice-tok"}, headers={}),
    )
    assert "origin" not in seen_delete_headers[2]
    assert res_403[7] == gr.skip()
    assert len(warnings) == 1

    # 4. 409 Conflict (busy/deleting): surfaces warning and leaves chat intact
    state["delete_status"] = 409
    res_409 = auth_handlers.delete_thread_authenticated("t-keep", "t-keep", request=req_with_origin)
    assert res_409[7] == gr.skip()
    assert len(warnings) == 2
    assert "busy" in warnings[-1].lower() or "deleting" in warnings[-1].lower()

    # 5. 503 Unavailable: surfaces warning and leaves chat intact
    state["delete_status"] = 503
    res_503 = auth_handlers.delete_thread_authenticated("t-keep", "t-keep", request=req_with_origin)
    assert res_503[7] == gr.skip()
    assert len(warnings) == 3

    # 6. 404 Already deleted: treated as cleanly deleted and resets to fresh
    state["delete_status"] = 404
    res_404 = auth_handlers.delete_thread_authenticated("t-gone", "t-gone", request=req_with_origin)
    assert res_404[6] == [] and res_404[7] is None

    # Confirm no /memory/ endpoint was ever called during thread deletion
    assert not any("/memory/" in p for p in seen_paths)


def test_authenticated_thread_handlers_return_to_sign_in_gate_on_401(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "fullstack")

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Authentication required."})

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )
    req = _fake_request(
        cookies={"agrivibe_session": "expired-tok"},
        headers={"origin": "http://localhost:7860"},
    )

    for res in (
        auth_handlers.open_thread_authenticated("t-1", request=req),
        auth_handlers.delete_thread_authenticated("t-1", "t-1", request=req),
        auth_handlers.fresh_authenticated(request=req),
    ):
        (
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
            threads_html,
        ) = res
        assert auth_gate.visible is True
        assert "expired" in auth_prompt.value.lower()
        assert chat_area.visible is False
        assert new_btn.visible is False
        assert sign_out.visible is False
        assert "Not signed in" in farmer_badge.value
        assert chat_msgs == [] and tid is None and turns == []
        assert threads_html.visible is False


def test_sidebar_init_js_handles_three_dot_menu_outside_click_propagation_and_delete_confirm():
    from pathlib import Path

    js = frontend_app.PAGE_INIT_JS
    # Menu toggle and independent per-row open/close
    assert "action === 'menu'" in js
    assert "wrap.classList.add('is-open')" in js
    assert "aria-expanded" in js
    # Outside click and Escape close all open menus
    assert "closeAllMenus" in js
    assert "event.key === 'Escape'" in js
    assert ".app-thread-menu-wrap" in js
    # Event propagation stopped so clicking dots or Delete never opens the conversation
    assert js.count("event.stopPropagation()") >= 2
    # Confirmation dialog before delete
    assert "confirm('Delete this conversation and its evidence?')" in js
    assert "agrivibe-open-trigger" in js
    assert "agrivibe-delete-trigger" in js

    css = (Path(__file__).resolve().parents[1] / "theme" / "style.css").read_text(encoding="utf-8")
    assert ".app-thread-dropdown" in css
    assert "display: none;" in css
    assert ".app-thread-menu-wrap.is-open .app-thread-dropdown" in css
    assert "color: #EF4444;" in css


def test_chat_scrollbar_hidden_without_disabling_scrolling():
    from pathlib import Path
    import re

    css = (Path(__file__).resolve().parents[1] / "theme" / "style.css").read_text(encoding="utf-8")

    # Targets only the chat scroll containers, hiding the scrollbar in Firefox and Chromium/WebKit.
    assert ".app-chat .bubble-wrap" in css
    assert ".app-chat .panel-wrap" in css
    assert "scrollbar-width: none;" in css
    assert ".app-chat .bubble-wrap::-webkit-scrollbar" in css
    assert ".app-chat .panel-wrap::-webkit-scrollbar" in css

    # Must NEVER set overflow: hidden or overflow-y: hidden on the chat scroll containers.
    for match in re.finditer(r"([^{}]*\.app-chat[^{}]*)\{([^}]*)\}", css):
        body = match.group(2).lower()
        assert "overflow: hidden" not in body
        assert "overflow-y: hidden" not in body
