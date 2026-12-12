from typing import Annotated

from fastapi import APIRouter, Depends, Path

from agrivibe.dependencies import get_memory_service
from agrivibe.models.memory import ForgetResponse, MemoryResponse
from agrivibe.service.memory import MemoryService

router = APIRouter(prefix="/memory", tags=["memory"])
UserId = Annotated[str, Path(min_length=1, max_length=100)]


@router.get("/{user_id}")
async def read_memory(user_id: UserId, service: Annotated[MemoryService, Depends(get_memory_service)]) -> MemoryResponse:
    """What AgriVibe remembers about this farmer: only facts they stated."""
    return MemoryResponse(user_id=user_id, facts=dict(await service.facts(user_id)))


@router.delete("/{user_id}")
async def forget(user_id: UserId, service: Annotated[MemoryService, Depends(get_memory_service)]) -> ForgetResponse:
    """Deletes everything saved for this farmer: their facts and their conversations. Other farmers are unaffected."""
    deleted = await service.forget(user_id)
    return ForgetResponse(user_id=user_id, deleted_facts=deleted["facts"], deleted_conversations=deleted["conversations"])
