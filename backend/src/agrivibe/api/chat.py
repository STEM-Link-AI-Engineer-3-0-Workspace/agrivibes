from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status

from agrivibe.auth.store import AuthStoreError
from agrivibe.config import Settings
from agrivibe.dependencies import get_auth_store, get_chat_service, get_current_session, get_settings
from agrivibe.models.chat import ChatRequest, ChatResponse
from agrivibe.service.chatting import ChatService, ThreadAccessDeniedError

router = APIRouter(tags=["agents"])


async def resolve_chat_user_id(
    http_request: Request,
    body: ChatRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    """Resolve farmer identity from verified session when auth is enabled, or request body when disabled."""
    if settings.auth_enabled:
        auth_store = get_auth_store(http_request)
        session = await get_current_session(http_request, settings, auth_store)
        if body.user_id is not None and body.user_id != session.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot act on behalf of another farmer.",
            )
        return session.user_id

    if body.user_id is None:
        raise HTTPException(
            status_code=422,
            detail=[{"loc": ["body", "user_id"], "msg": "Field required", "type": "missing"}],
        )
    return body.user_id


@router.post("/chat")
async def chat(
    http_request: Request,
    body: ChatRequest,
    user_id: Annotated[str, Depends(resolve_chat_user_id)],
    service: Annotated[ChatService, Depends(get_chat_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatResponse:
    """Chat with AgriVibe. The orchestrator decides which specialist agents to call."""
    if not settings.auth_enabled:
        return await service.chat(body.message, user_id, body.thread_id)

    effective_thread_id = body.thread_id or str(uuid4())

    # Reject legacy unowned or foreign checkpoints before claiming in chat_threads.
    orchestrator = getattr(service, "orchestrator", None)
    checkpointer = getattr(orchestrator, "checkpointer", None)
    if body.thread_id and checkpointer is not None:
        checkpoint_tuple = await checkpointer.aget_tuple({"configurable": {"thread_id": effective_thread_id}})
        if checkpoint_tuple is not None:
            owner = (checkpoint_tuple.metadata or {}).get("owner_user_id")
            if owner != user_id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access to this conversation thread is forbidden.",
                )

    auth_store = get_auth_store(http_request)
    try:
        owns_thread = await auth_store.claim_or_verify_thread(thread_id=effective_thread_id, user_id=user_id)
    except AuthStoreError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is unavailable.",
        ) from None

    if not owns_thread:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access to this conversation thread is forbidden.",
        )

    try:
        return await service.chat(body.message, user_id, effective_thread_id, enforce_thread_ownership=True)
    except ThreadAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access to this conversation thread is forbidden.",
        ) from None
