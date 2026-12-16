from typing import Annotated

from fastapi import APIRouter, Depends, Request

from agrivibe.config import Settings
from agrivibe.dependencies import get_answer_service, get_auth_store, get_current_session, get_settings
from agrivibe.models.ask import AskRequest, AskResponse
from agrivibe.service.answering import AnswerService

router = APIRouter(tags=["agents"])


async def _require_session_if_enabled(
    http_request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    if settings.auth_enabled:
        auth_store = get_auth_store(http_request)
        await get_current_session(http_request, settings, auth_store)


@router.post("/ask")
def ask(
    request: AskRequest,
    service: Annotated[AnswerService, Depends(get_answer_service)],
    _auth: Annotated[None, Depends(_require_session_if_enabled)],
) -> AskResponse:
    """Ask the RAG agent. Returns the answer as sentence and citation pairs."""
    return service.ask(request.question, request.thread_id)
