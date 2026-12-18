"""Authentication event handlers for Gradio when AUTH_ENABLED=true.

Security invariants:
- Extracts only the configured session cookie from `gr.Request` per request.
- Never stores cookies, session IDs, or tokens in `gr.State` or UI components.
- Never logs raw cookies, tokens, or session IDs.
- Forwards actual browser `Origin` and `Referer` headers to state-changing endpoints without manufacturing them.
"""

from __future__ import annotations

from collections.abc import Mapping
from http.cookies import CookieError, SimpleCookie

import gradio as gr

import settings
from api import client
from api.client import AccessForbidden, AuthenticationRequired, BackendUnavailable
from api.models import AuthSessionInfo, Turn
from contracts import page
from handlers import chat as chat_handlers
from handlers import conversations


def extract_session_cookie(request: gr.Request | None, cookie_name: str | None = None) -> str | None:
    """Extract only the configured session cookie as a single `name=value` Cookie header."""
    if request is None:
        return None
    target = cookie_name or settings.AUTH_COOKIE_NAME

    cookies = getattr(request, "cookies", None)
    if isinstance(cookies, Mapping):
        raw_val = cookies.get(target)
        if isinstance(raw_val, str) and raw_val.strip():
            return f"{target}={raw_val.strip()}"

    headers = getattr(request, "headers", None)
    if headers is not None:
        raw_header = headers.get("cookie")
        if isinstance(raw_header, str) and raw_header:
            parsed: SimpleCookie = SimpleCookie()
            try:
                parsed.load(raw_header)
            except (CookieError, ValueError, TypeError):
                return None
            morsel = parsed.get(target)
            if morsel is not None and morsel.value.strip():
                return f"{target}={morsel.value.strip()}"

    return None


def extract_origin_headers(request: gr.Request | None) -> tuple[str | None, str | None]:
    """Return actual browser `(Origin, Referer)` headers from `gr.Request`, never manufacturing them."""
    if request is None:
        return None, None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None, None
    origin = headers.get("origin")
    referer = headers.get("referer")
    return (
        origin.strip() if isinstance(origin, str) and origin.strip() else None,
        referer.strip() if isinstance(referer, str) and referer.strip() else None,
    )


def get_verified_session(request: gr.Request | None) -> AuthSessionInfo | None:
    """Validate the current browser request's session via `GET /auth/me`."""
    cookie_header = extract_session_cookie(request)
    if cookie_header is None:
        return None
    try:
        return client.agrivibe.auth_me(cookie_header=cookie_header)
    except (AuthenticationRequired, AccessForbidden):
        return None


def _signed_out_updates(
    *,
    expired: bool = False,
    message: str | None = None,
    alert_update=None,
):
    """Return UI updates hiding chat controls, clearing state, and showing the sign-in panel."""
    alert = alert_update if alert_update is not None else gr.Markdown(visible=False)
    return (
        alert,
        gr.Column(visible=True),  # auth_gate
        gr.Markdown(page.sign_in_prompt(expired=expired, message=message)),  # auth_prompt
        gr.Column(visible=False),  # chat_area
        gr.Button(visible=False),  # new
        gr.Button(visible=False),  # sign_out
        gr.Markdown(page.signed_out_farmer()),  # farmer_badge
        [],  # chat
        None,  # thread_id
        [],  # turns
        page.header(None, None, None),  # top
        gr.HTML(value="", visible=False),  # threads
    )


def load_authenticated_page(request: gr.Request):
    """`demo.load` handler when AUTH_ENABLED=true: validates session before exposing chat UI."""
    if not client.agrivibe.is_up():
        offline = gr.Markdown(page.offline_alert(settings.API), visible=True)
        return _signed_out_updates(alert_update=offline)

    try:
        session = get_verified_session(request)
    except BackendUnavailable:
        offline = gr.Markdown(page.offline_alert(settings.API), visible=True)
        return _signed_out_updates(alert_update=offline)

    if session is None:
        had_cookie = extract_session_cookie(request) is not None
        return _signed_out_updates(expired=had_cookie)

    try:
        alert, chat_msgs, tid, loaded_turns, top_hdr, threads_html = conversations.on_load(
            request,
            raise_on_unauthenticated=True,
        )
    except AuthenticationRequired:
        return _signed_out_updates(expired=True)

    return (
        alert,
        gr.Column(visible=False),  # auth_gate
        gr.Markdown(page.sign_in_prompt()),  # auth_prompt
        gr.Column(visible=True),  # chat_area
        gr.Button(visible=True),  # new
        gr.Button(visible=True),  # sign_out
        gr.Markdown(page.authenticated_farmer(session.email)),  # farmer_badge
        chat_msgs,
        tid,
        loaded_turns,
        top_hdr,
        threads_html,
    )


def answer_authenticated(
    question: str,
    thread_id: str | None,
    turns: list[Turn],
    request: gr.Request | None = None,
):
    """Authenticated chat handler: forwards per-request cookie and returns to login on 401."""
    try:
        chat_msgs, tid, new_turns, top_hdr, threads_html = chat_handlers.answer(
            question,
            thread_id,
            turns,
            request=request,
            raise_on_unauthenticated=True,
        )
    except AuthenticationRequired:
        return _signed_out_updates(expired=True)[1:]

    return (
        *(gr.skip(),) * 6,
        chat_msgs,
        tid,
        new_turns,
        top_hdr,
        threads_html,
    )


def fresh_authenticated(request: gr.Request | None = None):
    """Authenticated New Chat handler: resets active conversation and returns to login on 401."""
    try:
        result = conversations.fresh(request=request, raise_on_unauthenticated=True)
    except AuthenticationRequired:
        return _signed_out_updates(expired=True)[1:]

    return (*(gr.skip(),) * 6, *result)


def open_thread_authenticated(thread_id: str | None, request: gr.Request | None = None):
    """Authenticated thread-open handler: loads saved history and returns to login on 401."""
    try:
        result = conversations.open_thread(
            thread_id,
            request=request,
            raise_on_unauthenticated=True,
        )
    except AuthenticationRequired:
        return _signed_out_updates(expired=True)[1:]

    return (*(gr.skip(),) * 6, *result)


def delete_thread_authenticated(
    thread_id: str | None,
    active_thread_id: str | None = None,
    request: gr.Request | None = None,
):
    """Authenticated thread-delete handler: forwards cookie/origin and returns to login on 401."""
    try:
        result = conversations.delete_thread(
            thread_id,
            active_thread_id=active_thread_id,
            request=request,
            raise_on_unauthenticated=True,
        )
    except AuthenticationRequired:
        return _signed_out_updates(expired=True)[1:]

    return (*(gr.skip(),) * 6, *result)


def logout(request: gr.Request | None = None):
    """Revoke the active backend session forwarding actual browser Origin/Referer headers."""
    cookie_header = extract_session_cookie(request)
    origin, referer = extract_origin_headers(request)

    try:
        client.agrivibe.auth_logout(
            cookie_header=cookie_header,
            origin=origin,
            referer=referer,
        )
    except AuthenticationRequired:
        pass
    except AccessForbidden:
        gr.Warning("Sign out could not be verified for this request origin.")
        return (gr.skip(),) * 12
    except BackendUnavailable as error:
        gr.Warning(str(error))
        return (gr.skip(),) * 12

    return _signed_out_updates(message="You have been signed out.")
