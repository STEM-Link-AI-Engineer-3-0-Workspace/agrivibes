import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

T = TypeVar("T")


class ReadOnlyToolCache:
    """In-memory TTL cache for read-only tool results. Failures are never cached."""

    def __init__(self, ttl_s: float = 60.0, max_entries: int = 512):
        self.ttl_s = max(0.0, float(ttl_s))
        self.max_entries = max(1, int(max_entries))
        self._entries: dict[str, tuple[float, Any]] = {}

    @staticmethod
    def make_key(tool_name: str, payload: dict[str, Any]) -> str:
        serialized = json.dumps({"tool": tool_name, "args": payload}, sort_keys=True, default=str)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        return f"{tool_name}:{digest}"

    def clear(self) -> None:
        self._entries.clear()

    def get(self, key: str) -> tuple[bool, Any]:
        if self.ttl_s <= 0:
            return False, None
        item = self._entries.get(key)
        if item is None:
            return False, None
        expires_at, value = item
        if time.monotonic() >= expires_at:
            self._entries.pop(key, None)
            return False, None
        return True, value

    def set(self, key: str, value: Any) -> None:
        if self.ttl_s <= 0:
            return
        if len(self._entries) >= self.max_entries:
            oldest_key = next(iter(self._entries))
            self._entries.pop(oldest_key, None)
        self._entries[key] = (time.monotonic() + self.ttl_s, value)

    async def get_or_run(
        self,
        key: str,
        runner: Callable[[], Awaitable[T]],
        *,
        is_failure: Callable[[T], bool] | None = None,
    ) -> T:
        hit, cached_value = self.get(key)
        if hit:
            return cached_value
        result = await runner()
        if is_failure is None or not is_failure(result):
            self.set(key, result)
        return result
