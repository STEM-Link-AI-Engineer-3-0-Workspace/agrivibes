from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from agrivibe.config import Settings
from agrivibe.dependencies import get_auth_store, get_chat_service, get_current_session, get_settings
from agrivibe.models.chat import FeedbackRequest
from agrivibe.service.chatting import ChatService

router = APIRouter(tags=["agents"])


async def _require_session_if_enabled(
    http_request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    if settings.auth_enabled:
        auth_store = get_auth_store(http_request)
        await get_current_session(http_request, settings, auth_store)


@router.post("/feedback", status_code=204)
def feedback(
    request: FeedbackRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
    _auth: Annotated[None, Depends(_require_session_if_enabled)],
) -> None:
    """Record a farmer's 👍/👎 on one reply, as the `user_feedback` score on that reply's Langfuse trace."""
    if service.observability is None:
        raise HTTPException(503, "Feedback needs Langfuse, and the Langfuse keys are not set.")
    service.observability.feedback(request.trace_id, request.positive, request.comment)
