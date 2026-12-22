"""Shared Pydantic domain models (Team); imported by hot-path gateway modules and control plane."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class Team(BaseModel):
    """Authenticated Tomato product team and its routing, budget, and cache policy."""

    id: UUID
    name: str
    policy: str = "cheapest"
    rpm: int = 60
    budget_inr: float = 1000.0
    budget_tokens: int = 2_000_000
    blocked_topics: list[str] = Field(default_factory=list)
    cache_threshold: float = 0.95
    cache_ttl_s: int = 3600
    created_at: datetime | None = None
    key_id: UUID | None = None
