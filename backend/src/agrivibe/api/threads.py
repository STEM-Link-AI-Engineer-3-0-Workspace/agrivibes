"""Authenticated conversation-management APIs (`GET /threads`, `GET /threads/{thread_id}`, `DELETE /threads/{thread_id}`)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import AsyncExitStack
from datetime import datetime
from typing import Annotated, Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, Field, ValidationError

from agrivibe.api.auth import _require_auth_enabled, _validate_trusted_origin
from agrivibe.auth.store import AuthSession, AuthStoreError, PostgresAuthStore
from agrivibe.config import Settings
from agrivibe.dependencies import (
    get_auth_store,
    get_current_session,
    get_settings,
    get_thread_lock,
)
from agrivibe.service.history import ReconstructedTurn, reconstruct_turns_from_checkpoint
from agrivibe.service.thread_lock import ThreadLock

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/threads", tags=["threads"])


class ThreadSource(BaseModel):
    """Citation passage matching the frontend `Source` contract."""

    id: str
    source: str
    page: int
    text: str
    rerank_score: float | None = None


class ThreadFinding(BaseModel):
    """Specialist finding matching the frontend `Finding` contract."""

    summary: str
    data: dict[str, Any]
    sources: list[ThreadSource] = Field(default_factory=list)


class ThreadTurn(BaseModel):
    """One completed conversation turn matching the frontend `Turn` contract."""

    message: str
    answer: str
    tools_called: list[str]
    requirements: dict[str, str] | None = None
    findings: dict[str, ThreadFinding] = Field(default_factory=dict)
    seconds: float = 0.0
    trace_id: str | None = None


class ThreadSummaryResponse(BaseModel):
    """One conversation summary matching the frontend `ThreadSummary` contract."""

    thread_id: str
    title: str
    updated_at: datetime
    turns: int


class ThreadDetailResponse(ThreadSummaryResponse):
    """One conversation with chronological completed turns matching the frontend `Thread` contract."""

    history: list[ThreadTurn]


def _resolve_checkpointer(request: Request) -> Any:
    cp = getattr(request.app.state, "checkpointer", None)
    if cp is not None:
        return cp
    chat_service = getattr(request.app.state, "chat_service", None)
    orchestrator = getattr(chat_service, "orchestrator", None)
    return getattr(orchestrator, "checkpointer", None)


def _sanitize_sources(raw_sources: Any) -> list[ThreadSource]:
    if not isinstance(raw_sources, list):
        return []
    out: list[ThreadSource] = []
    for item in raw_sources:
        if not isinstance(item, Mapping):
            continue
        try:
            out.append(ThreadSource.model_validate(item))
        except ValidationError:
            continue
    return out


def _sanitize_findings(raw_findings: Mapping[str, Any] | None) -> dict[str, ThreadFinding]:
    if not isinstance(raw_findings, Mapping):
        return {}
    sanitized: dict[str, ThreadFinding] = {}
    for key, value in raw_findings.items():
        if not isinstance(key, str) or not isinstance(value, Mapping):
            continue
        summary = value.get("summary")
        data = value.get("data")
        if not isinstance(summary, str) or not isinstance(data, Mapping):
            continue
        raw_sources = value.get("sources")
        if raw_sources is None and isinstance(data, Mapping):
            raw_sources = data.get("sources")
        sanitized[key] = ThreadFinding(
            summary=summary,
            data=dict(data),
            sources=_sanitize_sources(raw_sources),
        )
    return sanitized


def _to_thread_turn(turn: ReconstructedTurn) -> ThreadTurn:
    return ThreadTurn(
        message=turn.message,
        answer=turn.answer,
        tools_called=list(turn.tools_called),
        requirements=dict(turn.requirements) if turn.requirements else None,
        findings=_sanitize_findings(turn.findings),
        seconds=0.0,
        trace_id=None,
    )


def _validate_thread_id_param(thread_id: str) -> str:
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return thread_id


@router.get("", response_model=list[ThreadSummaryResponse])
async def list_threads(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    session: Annotated[AuthSession, Depends(get_current_session)],
    auth_store: Annotated[PostgresAuthStore, Depends(get_auth_store)],
) -> list[ThreadSummaryResponse]:
    """List the authenticated farmer's active conversations, newest first."""
    _require_auth_enabled(settings)
    response.headers["Cache-Control"] = "no-store"

    try:
        records = await auth_store.list_threads(user_id=session.user_id)
    except AuthStoreError:
        logger.warning("Failed to list conversations for authenticated farmer.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history is temporarily unavailable.",
        ) from None

    return [
        ThreadSummaryResponse(
            thread_id=rec.thread_id,
            title=rec.title,
            updated_at=rec.updated_at,
            turns=rec.turn_count,
        )
        for rec in records
    ]


@router.get("/{thread_id}", response_model=ThreadDetailResponse)
async def get_thread(
    thread_id: str,
    http_request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    session: Annotated[AuthSession, Depends(get_current_session)],
    auth_store: Annotated[PostgresAuthStore, Depends(get_auth_store)],
) -> ThreadDetailResponse:
    """Return one active conversation owned by the authenticated farmer with chronological history."""
    _require_auth_enabled(settings)
    response.headers["Cache-Control"] = "no-store"
    cleaned_id = _validate_thread_id_param(thread_id)

    try:
        record = await auth_store.get_thread(thread_id=cleaned_id, user_id=session.user_id)
    except AuthStoreError:
        logger.warning("Failed to load conversation metadata.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history is temporarily unavailable.",
        ) from None

    # Return identical 404 for nonexistent, foreign-owned, and deleting threads.
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    history: list[ThreadTurn] = []
    checkpointer = _resolve_checkpointer(http_request)
    if checkpointer is not None:
        try:
            cp_tuple = await checkpointer.aget_tuple({"configurable": {"thread_id": record.thread_id}})
        except (psycopg.Error, PoolTimeout, TimeoutError) as error:
            logger.warning("Failed to load conversation checkpoint (%s).", type(error).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Conversation history is temporarily unavailable.",
            ) from None

        reconstructed = reconstruct_turns_from_checkpoint(cp_tuple)
        history = [_to_thread_turn(turn) for turn in reconstructed if turn.complete]

    return ThreadDetailResponse(
        thread_id=record.thread_id,
        title=record.title,
        updated_at=record.updated_at,
        turns=record.turn_count,
        history=history,
    )


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(
    thread_id: str,
    http_request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    session: Annotated[AuthSession, Depends(get_current_session)],
    auth_store: Annotated[PostgresAuthStore, Depends(get_auth_store)],
    thread_lock: Annotated[ThreadLock | None, Depends(get_thread_lock)],
) -> Response:
    """Safely delete one conversation owned by the authenticated farmer using persistent tombstones.

    Sequence under `thread_lock`:
    1. Atomically mark `deleting_at` (owner-scoped; retryable for already-deleting threads).
    2. Delete LangGraph checkpoints (`adelete_thread`).
    3. Delete the tombstoned `chat_threads` row.
    Never touches long-term farmer memory in `AsyncPostgresStore`.
    """
    _require_auth_enabled(settings)
    _validate_trusted_origin(http_request, settings)
    cleaned_id = _validate_thread_id_param(thread_id)
    checkpointer = _resolve_checkpointer(http_request)

    async with AsyncExitStack() as stack:
        if thread_lock is not None:
            try:
                await stack.enter_async_context(thread_lock.acquire(cleaned_id))
            except TimeoutError:
                logger.warning("Timed out waiting for conversation thread lock during deletion.")
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="This conversation is currently busy. Please try again in a moment.",
                ) from None
            except (psycopg.Error, PoolTimeout) as error:
                logger.warning("Failed to acquire thread lock during deletion (%s).", type(error).__name__)
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Database is temporarily unavailable.",
                ) from None

        try:
            marked = await auth_store.mark_thread_deleting(thread_id=cleaned_id, user_id=session.user_id)
        except AuthStoreError:
            logger.warning("Failed to mark conversation for deletion.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Conversation deletion is temporarily unavailable.",
            ) from None

        # Identical 404 for nonexistent and foreign-owned threads.
        if not marked:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )

        if checkpointer is not None:
            try:
                await checkpointer.adelete_thread(cleaned_id)
            except Exception as error:  # noqa: BLE001 - preserve tombstone and return 503 on any checkpointer failure
                logger.warning(
                    "Failed to delete conversation checkpoints (%s); tombstone preserved for retry.",
                    type(error).__name__,
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Conversation deletion is temporarily unavailable.",
                ) from None

        try:
            await auth_store.delete_thread(thread_id=cleaned_id, user_id=session.user_id)
        except AuthStoreError:
            logger.warning("Failed to delete tombstoned conversation metadata; tombstone preserved for retry.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Conversation deletion is temporarily unavailable.",
            ) from None

    return Response(status_code=status.HTTP_204_NO_CONTENT, headers={"Cache-Control": "no-store"})
