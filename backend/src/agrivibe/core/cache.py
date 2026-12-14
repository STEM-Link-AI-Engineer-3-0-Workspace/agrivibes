"""A short-lived cache for read-only tool results (Extension Sprint, Case 2).

The same weather question asked twice in a few minutes should not call FieldSat twice. The cache sits
around the Weather and Farm Context agents' tool calls, as middleware, the same way the guardrails do.
"""

import json
import time
from collections.abc import Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from agrivibe.core.guardrails import record


class ToolCache(AgentMiddleware):
    """Remembers a tool's reply for `ttl_s` seconds, keyed by the tool's name and its inputs.

    Rules, each one a decision:
    - Only successful replies are stored. A failed call is never cached, so the next try asks the server again.
    - The key uses the field the call really ran on (the runtime context), not the field_id the model wrote.
      FieldSatReport pins the field further in, so by the time the call reaches this middleware the model's
      value can still be wrong. Keying on it could answer one field's question with another field's data.
    - It is shared by every farmer: weather and satellite data describe the field, not the person asking.
    - It lives in process memory. A restart empties it, and the baseline runs one worker for the same reason.

    Attach it only to agents whose tools are read-only. A cached write would not happen the second time.
    """

    def __init__(self, ttl_s: float, max_entries: int = 256, clock: Callable[[], float] = time.monotonic):
        """Initializes the cache.

        Args:
            ttl_s: How long a reply is kept, in seconds. 0 or less switches the cache off.
            max_entries: The most replies kept. When full, the oldest goes first.
            clock: Returns seconds. Tests pass a fake one so nothing has to sleep.
        """
        super().__init__()
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.clock = clock
        self._items: dict[tuple[str, str], tuple[float, ToolMessage]] = {}

    def __len__(self) -> int:
        return len(self._items)

    def key(self, request) -> tuple[str, str]:
        """The tool's name and its inputs as canonical JSON, with the field taken from the context."""
        args = dict(request.tool_call["args"])
        field_id = getattr(request.runtime.context, "field_id", None)
        if field_id is not None:
            args["field_id"] = field_id
        return request.tool_call["name"], json.dumps(args, sort_keys=True, default=str)

    async def awrap_tool_call(self, request, handler):
        if self.ttl_s <= 0:
            return await handler(request)
        key = self.key(request)
        hit = self._items.get(key)
        if hit is not None:
            stored_at, message = hit
            if self.clock() - stored_at < self.ttl_s:
                # Observability, like tool_error: it shows in the response and in the trace that the server was not asked.
                record("tool_cache_hit", key[0])
                # A copy, with this call's id: the model matches a reply to its call by id, and must not share state.
                return message.model_copy(update={"tool_call_id": request.tool_call["id"]}, deep=True)
            del self._items[key]
        result = await handler(request)
        if isinstance(result, ToolMessage) and result.status != "error":
            if len(self._items) >= self.max_entries:
                del self._items[next(iter(self._items))]  # dicts keep insertion order, so this is the oldest
            self._items[key] = (self.clock(), result.model_copy(deep=True))
        return result