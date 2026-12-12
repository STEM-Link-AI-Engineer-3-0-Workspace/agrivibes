"""Case 4: what AgriVibe remembers about a farmer, and forgetting it on request."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore

from agrivibe.agents.orchestrator.memory import FarmerProfile, load_profile, profile_namespace

THREADS = "threads"  # ("threads", user_id) holds one item per conversation, so a farmer's threads can be deleted


class MemoryService:
    """Reads and deletes one farmer's long-term memory: their stated facts and their conversations.

    Args:
        store: The orchestrator's long-term store (Postgres in production, in memory in tests).
        checkpointer: The orchestrator's checkpointer, which holds every conversation by thread_id.
    """

    def __init__(self, store: BaseStore, checkpointer: BaseCheckpointSaver | None = None):
        self.store = store
        self.checkpointer = checkpointer

    async def facts(self, user_id: str) -> FarmerProfile:
        """The facts saved for this farmer. Empty when there are none."""
        return await load_profile(self.store, user_id)

    async def add_thread(self, user_id: str, thread_id: str) -> None:
        """Notes that this conversation belongs to this farmer, so forget() can delete it later."""
        await self.store.aput((THREADS, user_id), thread_id, {})

    async def forget(self, user_id: str) -> dict[str, int]:
        """Deletes everything saved for this farmer, and nothing for anyone else.

        Returns:
            How many facts and conversations were deleted.
        """
        facts = len(await self.facts(user_id))
        for item in await self._all(profile_namespace(user_id)):
            await self.store.adelete(item.namespace, item.key)
        threads = await self._all((THREADS, user_id))
        for item in threads:
            if self.checkpointer is not None:
                await self.checkpointer.adelete_thread(item.key)
            await self.store.adelete(item.namespace, item.key)
        return {"facts": facts, "conversations": len(threads)}

    async def _all(self, namespace: tuple[str, ...]):
        """Every item under a namespace. search() pages, so keep asking until a page comes back short."""
        items, offset = [], 0
        while True:
            page = await self.store.asearch(namespace, limit=100, offset=offset)
            items += [i for i in page if i.namespace == namespace]
            if len(page) < 100:
                return items
            offset += 100
