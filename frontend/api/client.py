"""The HTTP calls to the AgriVibe backend, with every failure turned into one readable error.

The full-stack backend decides identity on the server. Explicit Lesson 2 mode sends a demo user id
only when authentication is disabled. When authentication is enabled, browser session cookies are
forwarded per request via explicit headers and never persisted in the shared httpx cookie jar.
"""

import http.cookiejar
import re
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter, ValidationError

import settings
from api.models import AuthSessionInfo, ChatReply, Thread, ThreadSummary

# A multi-agent turn usually takes 15 to 45 seconds, but a decision question has taken two minutes.
TIMEOUT_SECONDS = 180.0

UNREADABLE = "AgriVibe sent a reply the app could not read."

# Backend generates UUID4 thread IDs and accepts single-segment string IDs; forbid dots,
# path separators, percent-encoding, query/fragment delimiters, and whitespace.
_THREAD_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


class _RejectAllCookiesPolicy(http.cookiejar.DefaultCookiePolicy):
    """CookiePolicy that prevents httpx from ever storing or auto-sending cookies across requests."""

    def set_ok(self, cookie, request) -> bool:
        return False

    def return_ok(self, cookie, request) -> bool:
        return False


class BackendUnavailable(Exception):
    """The UI got no usable answer. The message is written for the farmer and safe to show."""


class ConversationNotFound(BackendUnavailable):
    """The conversation no longer exists, for example because it was deleted in another tab."""


class AuthenticationRequired(BackendUnavailable):
    """The backend rejected the request with HTTP 401; the user must sign in again."""


class AccessForbidden(BackendUnavailable):
    """The backend rejected the request with HTTP 403."""


class ConversationConflict(BackendUnavailable):
    """The backend rejected the request with HTTP 409 because the conversation is busy or being deleted."""


def _encode_thread_id(thread_id: str) -> str:
    """Validate and URL-encode a conversation thread ID as a single safe path segment."""
    if not isinstance(thread_id, str) or not _THREAD_ID_RE.fullmatch(thread_id):
        raise BackendUnavailable("Invalid conversation identifier.")
    return quote(thread_id, safe="")


def _request_headers(
    *,
    cookie_header: str | None = None,
    origin: str | None = None,
    referer: str | None = None,
) -> dict[str, str] | None:
    headers: dict[str, str] = {}
    if cookie_header:
        headers["Cookie"] = cookie_header
    if origin:
        headers["Origin"] = origin
    if referer:
        headers["Referer"] = referer
    return headers or None


class AgriVibeClient:
    """Calls the AgriVibe backend over HTTP without sharing per-user cookies across requests."""

    def __init__(
        self,
        base_url: str,
        timeout: float = TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
        *,
        lesson2_user_id: str | None = None,
        auth_enabled: bool = False,
    ):
        """Initializes the client.

        Args:
            base_url: Where the backend runs, for example http://127.0.0.1:8000.
            timeout: Seconds to wait for one call. A chat turn is the slowest.
            transport: Tests pass an httpx.MockTransport here instead of a real network.
            lesson2_user_id: Demo user ID used only when auth_enabled is False.
            auth_enabled: When True, omits client-supplied user_id from POST /chat.
        """
        non_storing_jar = http.cookiejar.CookieJar(policy=_RejectAllCookiesPolicy())
        self.http = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            cookies=non_storing_jar,
        )
        self.lesson2_user_id = lesson2_user_id
        self.auth_enabled = auth_enabled

    def is_up(self) -> bool:
        """Returns True when GET /health answers {"status": "ok"}."""
        try:
            return self.http.get("/health", timeout=5).json().get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    def auth_me(self, *, cookie_header: str | None = None) -> AuthSessionInfo:
        """Resolves the authenticated farmer session via GET /auth/me."""
        headers = _request_headers(cookie_header=cookie_header)
        return read(AuthSessionInfo, self._call("GET", "/auth/me", headers=headers))

    def auth_logout(
        self,
        *,
        cookie_header: str | None = None,
        origin: str | None = None,
        referer: str | None = None,
    ) -> None:
        """Revokes the authenticated session via POST /auth/logout, forwarding actual browser origin headers."""
        headers = _request_headers(cookie_header=cookie_header, origin=origin, referer=referer)
        self._call("POST", "/auth/logout", headers=headers)

    def chat(
        self,
        message: str,
        thread_id: str | None = None,
        *,
        cookie_header: str | None = None,
    ) -> ChatReply:
        """Sends one message to the orchestrator. None starts a new conversation."""
        body: dict[str, Any] = {"message": message, "thread_id": thread_id}
        if not self.auth_enabled and self.lesson2_user_id is not None:
            body["user_id"] = self.lesson2_user_id
        headers = _request_headers(cookie_header=cookie_header)
        return read(ChatReply, self._call("POST", "/chat", json=body, headers=headers))

    def feedback(
        self,
        trace_id: str,
        positive: bool,
        *,
        cookie_header: str | None = None,
    ) -> None:
        """Sends the farmer's 👍/👎 on one reply. The backend stores it as a Langfuse score (Lesson 3)."""
        headers = _request_headers(cookie_header=cookie_header)
        self._call("POST", "/feedback", json={"trace_id": trace_id, "positive": positive}, headers=headers)

    def list_threads(self, *, cookie_header: str | None = None) -> list[ThreadSummary]:
        """The farmer's conversations, the most recently used first."""
        if self.lesson2_user_id is not None:
            return []  # The Session 2 backend has no saved-conversation endpoints.
        headers = _request_headers(cookie_header=cookie_header)
        return read(list[ThreadSummary], self._call("GET", "/threads", headers=headers))

    def get_thread(self, thread_id: str, *, cookie_header: str | None = None) -> Thread:
        """One conversation with every turn and its evidence."""
        if self.lesson2_user_id is not None:
            raise ConversationNotFound("Lesson 2 conversations cannot be reopened. Start a new one.")
        encoded_id = _encode_thread_id(thread_id)
        headers = _request_headers(cookie_header=cookie_header)
        return read(Thread, self._call("GET", f"/threads/{encoded_id}", headers=headers))

    def delete_thread(
        self,
        thread_id: str,
        *,
        cookie_header: str | None = None,
        origin: str | None = None,
        referer: str | None = None,
    ) -> None:
        """Deletes one conversation, forwarding actual browser origin headers when provided."""
        if self.lesson2_user_id is not None:
            raise BackendUnavailable("The Lesson 2 backend does not support deleting conversations.")
        encoded_id = _encode_thread_id(thread_id)
        headers = _request_headers(cookie_header=cookie_header, origin=origin, referer=referer)
        self._call("DELETE", f"/threads/{encoded_id}", headers=headers)

    def _call(self, method: str, path: str, **kwargs) -> Any:
        """Makes one request and returns its JSON body, or None for an empty one.

        Raises:
            AuthenticationRequired: The backend answered 401.
            AccessForbidden: The backend answered 403.
            ConversationNotFound: The backend answered 404.
            ConversationConflict: The backend answered 409.
            BackendUnavailable: The backend was down, too slow, failed or sent something unreadable.
        """
        try:
            response = self.http.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json() if response.content else None
        except httpx.TimeoutException as error:
            raise BackendUnavailable("AgriVibe took too long to answer. Try again in a moment.") from error
        except httpx.ConnectError as error:
            raise BackendUnavailable("AgriVibe's advisory service is not reachable right now.") from error
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 401:
                raise AuthenticationRequired("Please sign in to continue.") from None
            if status == 403:
                raise AccessForbidden("You do not have permission to perform this action.") from None
            if status == 404:
                raise ConversationNotFound("That conversation no longer exists. Start a new one.") from error
            if status == 409:
                raise ConversationConflict(
                    "This conversation is currently busy or being deleted. Try again in a moment or start a new chat."
                ) from None
            if status == 422:
                try:
                    payload = error.response.json()
                    detail = payload.get("detail", []) if isinstance(payload, dict) else []
                except ValueError:
                    detail = []
                if isinstance(detail, list) and any(
                    isinstance(item, dict) and item.get("loc") == ["body", "message"]
                    and item.get("type") == "string_too_long" for item in detail
                ):
                    raise BackendUnavailable("That message could not be sent. Keep it under 2000 characters.") from error
                raise BackendUnavailable(
                    "The app and advisory service disagree on the request format. Please contact the instructor."
                ) from error
            raise BackendUnavailable(
                f"AgriVibe's advisory service had a problem (HTTP {status}). Try again in a moment."
            ) from error
        except httpx.HTTPError as error:
            raise BackendUnavailable("AgriVibe's advisory service did not respond properly. Try again.") from error
        except ValueError as error:  # not JSON
            raise BackendUnavailable(UNREADABLE) from error


def read(shape: Any, data: Any) -> Any:
    """Parses a response body into the UI's models.

    Raises:
        BackendUnavailable: The body is not in the shape the UI expects.
    """
    try:
        return TypeAdapter(shape).validate_python(data)
    except ValidationError as error:
        raise BackendUnavailable(UNREADABLE) from error


# The one client the page uses. Handlers look it up as `client.agrivibe` when they run, so tests
# can swap it for a fake.
agrivibe = AgriVibeClient(
    settings.API,
    timeout=settings.TIMEOUT,
    lesson2_user_id=settings.LESSON2_USER_ID if settings.BACKEND_MODE == "lesson2" else None,
    auth_enabled=settings.AUTH_ENABLED,
)
