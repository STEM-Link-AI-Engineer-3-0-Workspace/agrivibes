
"""The HTTP calls to the AgriVibe backend, with every failure turned into one readable error.

The full-stack backend requires a farmer id on every chat request. Lesson 2 mode uses
its own demo user id. Saved-conversation endpoints are optional because not every
backend deployment exposes them.
"""

from typing import Any

import httpx
from pydantic import TypeAdapter, ValidationError

import settings
from api.models import ChatReply, Thread, ThreadSummary

TIMEOUT_SECONDS = 180.0
UNREADABLE = "AgriVibe sent a reply the app could not read."


class BackendUnavailable(Exception):
    """The UI got no usable answer. The message is written for the farmer and safe to show."""


class ConversationNotFound(BackendUnavailable):
    """The conversation no longer exists, or cannot be reopened."""


class AgriVibeClient:
    """Calls the AgriVibe backend over HTTP."""

    def __init__(
        self,
        base_url: str,
        timeout: float = TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
        *,
        lesson2_user_id: str | None = None,
        farmer_id: str | None = None,
        supports_saved_conversations: bool = True,
    ):
        self.http = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        )
        self.lesson2_user_id = lesson2_user_id
        self.farmer_id = farmer_id
        self.supports_saved_conversations = supports_saved_conversations and lesson2_user_id is None

    def is_up(self) -> bool:
        """Returns True when GET /health answers {"status": "ok"}."""
        try:
            return self.http.get("/health", timeout=5).json().get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    def chat(self, message: str, thread_id: str | None = None) -> ChatReply:
        """Sends one message to the orchestrator. None starts a new conversation."""
        body = {
            "message": message,
            "thread_id": thread_id,
        }

        user_id = self.lesson2_user_id or self.farmer_id
        if user_id is not None:
            body["user_id"] = user_id

        return read(ChatReply, self._call("POST", "/chat", json=body))

    def feedback(self, trace_id: str, positive: bool) -> None:
        """Sends the farmer's feedback on one reply."""
        self._call(
            "POST",
            "/feedback",
            json={"trace_id": trace_id, "positive": positive},
        )

    def list_threads(self) -> list[ThreadSummary]:
        """Returns saved conversations when the backend supports them."""
        if not self.supports_saved_conversations:
            return []
        return read(
            list[ThreadSummary],
            self._call("GET", "/threads"),
        )

    def get_thread(self, thread_id: str) -> Thread:
        """Loads a saved conversation."""
        if not self.supports_saved_conversations:
            raise ConversationNotFound(
                "This conversation cannot be reopened because saved conversations are not available in this deployment. Start a new conversation."
            )
        return read(
            Thread,
            self._call("GET", f"/threads/{thread_id}"),
        )

    def delete_thread(self, thread_id: str) -> None:
        """Deletes one saved conversation."""
        if not self.supports_saved_conversations:
            raise BackendUnavailable(
                "This backend does not support deleting saved conversations."
            )
        self._call("DELETE", f"/threads/{thread_id}")

    def _call(self, method: str, path: str, **kwargs) -> Any:
        """Makes one request and returns its JSON body, or None for an empty one."""
        try:
            response = self.http.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json() if response.content else None

        except httpx.TimeoutException as error:
            raise BackendUnavailable(
                "AgriVibe took too long to answer. Try again in a moment."
            ) from error

        except httpx.ConnectError as error:
            raise BackendUnavailable(
                "AgriVibe's advisory service is not reachable right now."
            ) from error

        except httpx.HTTPStatusError as error:
            status = error.response.status_code

            if status == 404:
                raise ConversationNotFound(
                    "That conversation no longer exists. Start a new one."
                ) from error

            if status == 422:
                try:
                    payload = error.response.json()
                    detail = payload.get("detail", []) if isinstance(payload, dict) else []
                except ValueError:
                    detail = []

                if isinstance(detail, list) and any(
                    isinstance(item, dict)
                    and item.get("loc") == ["body", "message"]
                    and item.get("type") == "string_too_long"
                    for item in detail
                ):
                    raise BackendUnavailable(
                        "That message could not be sent. Keep it under 2000 characters."
                    ) from error

                raise BackendUnavailable(
                    "The app and advisory service disagree on the request format. "
                    "Please contact the instructor."
                ) from error

            raise BackendUnavailable(
                f"AgriVibe's advisory service had a problem (HTTP {status}). "
                "Try again in a moment."
            ) from error

        except httpx.HTTPError as error:
            raise BackendUnavailable(
                "AgriVibe's advisory service did not respond properly. Try again."
            ) from error

        except ValueError as error:
            raise BackendUnavailable(UNREADABLE) from error


def read(shape: Any, data: Any) -> Any:
    """Parses a response body into the UI's models."""
    try:
        return TypeAdapter(shape).validate_python(data)
    except ValidationError as error:
        raise BackendUnavailable(UNREADABLE) from error


# The one client the page uses. Handlers look it up as `client.agrivibe` when they run.
agrivibe = AgriVibeClient(
    settings.API,
    timeout=settings.TIMEOUT,
    lesson2_user_id=(
        settings.LESSON2_USER_ID
        if settings.BACKEND_MODE == "lesson2"
        else None
    ),
    farmer_id=(
        settings.FARMER_ID
        if settings.BACKEND_MODE == "fullstack"
        else None
    ),
    # The current backend exposes /chat but not /threads.
    supports_saved_conversations=False,
)
