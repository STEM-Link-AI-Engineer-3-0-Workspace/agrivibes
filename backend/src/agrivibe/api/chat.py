import logging
from contextlib import AsyncExitStack
from typing import Annotated, Any
from uuid import uuid4

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, status
from psycopg_pool import PoolTimeout

from agrivibe.auth.store import AuthStoreError, PostgresAuthStore, ThreadDeletingError
from agrivibe.config import Settings
from agrivibe.dependencies import (
    get_auth_store,
    get_chat_service,
    get_current_session,
    get_settings,
    get_thread_lock,
)
from agrivibe.models.chat import ChatRequest, ChatResponse
from agrivibe.service.chatting import ChatService, ThreadAccessDeniedError
from agrivibe.service.history import reconstruct_turns_from_checkpoint
from agrivibe.service.thread_lock import ThreadLock

logger = logging.getLogger(__name__)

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


async def _sync_thread_metadata(
    *,
    auth_store: PostgresAuthStore,
    checkpointer: Any,
    thread_id: str,
    user_id: str,
) -> None:
    """Reconcile thread title, authoritative completed turn count, and timestamps from checkpoint state.

    Never uses an unconditional increment fallback and never turns an already-successful chat
    response into HTTP 500. Preserves `asyncio.CancelledError` by catching only `Exception`.
    """
    if checkpointer is None:
        logger.warning("Skipping conversation metadata update: checkpointer is unavailable.")
        return

    try:
        cp_tuple = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
    except Exception as error:  # noqa: BLE001 - best-effort metadata sync must not fail chat
        logger.warning("Failed to retrieve checkpoint for conversation metadata (%s).", type(error).__name__)
        return

    if cp_tuple is None:
        logger.warning("Skipping conversation metadata update: checkpoint not found after chat.")
        return

    try:
        turns = reconstruct_turns_from_checkpoint(cp_tuple)
    except Exception as error:  # noqa: BLE001 - best-effort metadata sync must not fail chat
        logger.warning("Failed to reconstruct checkpoint turns for metadata (%s).", type(error).__name__)
        return

    completed_turns = sum(1 for turn in turns if turn.complete)
    if completed_turns <= 0:
        logger.warning("Skipping conversation metadata update: no completed turns in checkpoint.")
        return

    # Recover the original conversation title from the earliest valid farmer message so
    # retries and later reconciliation preserve the true opening question.
    earliest_message = next(
        (turn.message for turn in turns if isinstance(turn.message, str) and turn.message.strip()),
        None,
    )

    try:
        await auth_store.record_thread_turn(
            thread_id=thread_id,
            user_id=user_id,
            first_message=earliest_message,
            turn_count=completed_turns,
        )
    except Exception as error:  # noqa: BLE001 - best-effort metadata sync must not fail chat
        logger.warning("Failed to persist conversation metadata (%s).", type(error).__name__)


@router.post("/chat")
async def chat(
    http_request: Request,
    body: ChatRequest,
    user_id: Annotated[str, Depends(resolve_chat_user_id)],
    service: Annotated[ChatService, Depends(get_chat_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    thread_lock: Annotated[ThreadLock | None, Depends(get_thread_lock)],
) -> ChatResponse:
    """Chat with AgriVibe. The orchestrator decides which specialist agents to call."""
    if not settings.auth_enabled:
        return await service.chat(body.message, user_id, body.thread_id)

    effective_thread_id = body.thread_id or str(uuid4())
    auth_store = get_auth_store(http_request)
    orchestrator = getattr(service, "orchestrator", None)
    checkpointer = getattr(orchestrator, "checkpointer", None)

    async with AsyncExitStack() as stack:
        if thread_lock is not None:
            try:
                await stack.enter_async_context(thread_lock.acquire(effective_thread_id))
            except TimeoutError:
                logger.warning("Timed out waiting for conversation thread lock.")
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="This conversation is currently busy. Please try again in a moment.",
                ) from None
            except (psycopg.Error, PoolTimeout) as error:
                logger.warning("Failed to acquire conversation thread lock (%s).", type(error).__name__)
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Database is temporarily unavailable.",
                ) from None

        # Reject legacy unowned or foreign checkpoints before claiming in chat_threads.
        if body.thread_id and checkpointer is not None:
            checkpoint_tuple = await checkpointer.aget_tuple({"configurable": {"thread_id": effective_thread_id}})
            if checkpoint_tuple is not None:
                owner = (checkpoint_tuple.metadata or {}).get("owner_user_id")
                if owner != user_id:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Access to this conversation thread is forbidden.",
                    )

        try:
            owns_thread = await auth_store.claim_or_verify_thread(thread_id=effective_thread_id, user_id=user_id)
        except ThreadDeletingError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This conversation is being deleted and cannot accept new messages.",
            ) from None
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
            response = await service.chat(body.message, user_id, effective_thread_id, enforce_thread_ownership=True)
        except ThreadAccessDeniedError:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access to this conversation thread is forbidden.",
            ) from None

        await _sync_thread_metadata(
            auth_store=auth_store,
            checkpointer=checkpointer,
            thread_id=effective_thread_id,
            user_id=user_id,
        )
        return response
