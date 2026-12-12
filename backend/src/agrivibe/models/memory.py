"""Bodies for /memory (Case 4)."""

from pydantic import BaseModel, Field


class MemoryResponse(BaseModel):
    """The facts AgriVibe keeps about one farmer."""

    user_id: str
    facts: dict[str, str] = Field(
        description="Stated facts by name: field_id, variety, sowing_date. Empty when nothing is saved.",
        examples=[{"field_id": "SL-PADDY-MINNERIYA", "variety": "BG 300", "sowing_date": "2026-10-10"}],
    )


class ForgetResponse(BaseModel):
    """What DELETE /memory/{user_id} removed."""

    user_id: str
    deleted_facts: int
    deleted_conversations: int
