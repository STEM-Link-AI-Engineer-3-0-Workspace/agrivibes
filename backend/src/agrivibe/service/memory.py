"""Persistent farmer memory deletion over LangGraph BaseStore with per-farmer locking."""

from __future__ import annotations

from contextlib import nullcontext

import psycopg
from langgraph.store.base import BaseStore
from psycopg_pool import PoolTimeout

from agrivibe.service.farmer_lock import FarmerLock

DEFAULT_DELETE_BATCH_SIZE = 100


class MemoryStoreError(Exception):
    """Sanitized storage error raised when farmer memory deletion fails."""


def validate_farmer_id(user_id: str) -> str:
    """Validate a farmer identifier before constructing a Store namespace."""
    if (
        not isinstance(user_id, str)
        or not user_id
        or len(user_id) > 100
        or user_id != user_id.strip()
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in user_id)
    ):
        raise ValueError("user_id must be a valid non-empty farmer identifier without whitespace.")
    return user_id


async def delete_farmer_memory(
    store: BaseStore,
    user_id: str,
    *,
    farmer_lock: FarmerLock | None = None,
    batch_size: int = DEFAULT_DELETE_BATCH_SIZE,
) -> int:
    """Delete all LangGraph Store records under `("farmers", user_id)` including nested namespaces.

    - Coordinates with memory writers using the shared per-farmer lock (`PostgresFarmerLock`
      or `PerFarmerAsyncLock`).
    - Iterates batches without pagination offset drift by deleting each returned batch before
      requesting the next batch.
    - Leaves conversation checkpoints, thread ownership, and authentication records untouched.
    """
    validated_id = validate_farmer_id(user_id)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    prefix = ("farmers", validated_id)
    deleted_count = 0
    lock_cm = farmer_lock.acquire(validated_id) if farmer_lock is not None else nullcontext()

    try:
        async with lock_cm:
            while True:
                batch = await store.asearch(prefix, limit=batch_size)
                if not batch:
                    break
                for item in batch:
                    await store.adelete(item.namespace, item.key)
                    deleted_count += 1
    except (psycopg.Error, PoolTimeout, TimeoutError):
        raise MemoryStoreError("Memory storage is unavailable.") from None

    return deleted_count
