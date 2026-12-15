"""In-process per-farmer asynchronous locking for farmer memory updates.

Serializes read-merge-write operations for the same `user_id` within a single
Python process so concurrent requests for one farmer do not interleave
`store.aget()` and `store.aput()`, while requests for different farmers run
concurrently.

Note: This utility provides in-process `asyncio.Lock` synchronization only.
It does NOT provide cross-process or distributed locking.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


@dataclass
class _LockEntry:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiters: int = 0


class PerFarmerAsyncLock:
    """Reference-counted per-farmer `asyncio.Lock` registry with automatic cleanup."""

    def __init__(self) -> None:
        self._entries: dict[str, _LockEntry] = {}

    @property
    def active_lock_count(self) -> int:
        """Number of farmer IDs currently holding or waiting on a lock."""
        return len(self._entries)

    @asynccontextmanager
    async def acquire(self, user_id: str) -> AsyncIterator[None]:
        entry = self._entries.get(user_id)
        if entry is None:
            entry = _LockEntry()
            self._entries[user_id] = entry
        entry.waiters += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.waiters -= 1
            if entry.waiters == 0 and self._entries.get(user_id) is entry:
                del self._entries[user_id]
