"""Secure farmer memory deletion API (`DELETE /memory/{user_id}`)."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from langgraph.store.base import BaseStore
from pydantic import BaseModel

from agrivibe.api.auth import _validate_trusted_origin
from agrivibe.config import Settings
from agrivibe.dependencies import (
    get_auth_store,
    get_current_session,
    get_farmer_lock,
    get_memory_store,
    get_settings,
)
from agrivibe.service.farmer_lock import FarmerLock
from agrivibe.service.memory import MemoryStoreError, delete_farmer_memory, validate_farmer_id

logger = logging.getLogger(__name__)

router = APIRouter(tags=["memory"])


class MemoryDeleteResponse(BaseModel):
    """Summary returned after deleting a farmer's persistent LangGraph Store records."""

    user_id: str
    deleted: bool
    deleted_count: int


@router.delete("/memory/{user_id}", response_model=MemoryDeleteResponse)
async def delete_memory(
    user_id: str,
    http_request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    store: Annotated[BaseStore, Depends(get_memory_store)],
    farmer_lock: Annotated[FarmerLock | None, Depends(get_farmer_lock)],
) -> MemoryDeleteResponse:
    """Delete all persistent LangGraph Store memory records belonging to one farmer.

    When authentication is enabled, identity is derived exclusively from the verified
    server-side session and attempts to target another farmer return HTTP 403.
    Conversation checkpoints and authentication records are not deleted.
    """
    if settings.auth_enabled:
        auth_store = get_auth_store(http_request)
        session = await get_current_session(http_request, settings, auth_store)
        if http_request.headers.get("origin") or http_request.headers.get("referer"):
            _validate_trusted_origin(http_request, settings)
        if user_id != session.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot delete another farmer's memory.",
            )
        effective_user_id = session.user_id
    else:
        try:
            effective_user_id = validate_farmer_id(user_id)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

    try:
        deleted_count = await delete_farmer_memory(
            store,
            effective_user_id,
            farmer_lock=farmer_lock,
        )
    except MemoryStoreError:
        logger.warning("Farmer memory deletion failed due to storage error.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory storage is unavailable.",
        ) from None

    response.headers["Cache-Control"] = "no-store"
    return MemoryDeleteResponse(
        user_id=effective_user_id,
        deleted=deleted_count > 0,
        deleted_count=deleted_count,
    )
