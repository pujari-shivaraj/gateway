"""Automated evaluation test hooks (/api/eval/team and /api/eval/providers); off the hot path."""

import logging
import uuid

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from shared.config import get_settings
from shared.db import RETRYABLE_DB_ERRORS, create_db_pool
from shared.keys import generate_api_key

logger = logging.getLogger(__name__)

INSERT_TEAM_SQL = """
INSERT INTO teams (name, rpm, budget_inr, blocked_topics)
VALUES ($1, $2, $3, $4)
RETURNING id
"""

INSERT_KEY_SQL = """
INSERT INTO api_keys (team_id, key_prefix, key_hash)
VALUES ($1, $2, $3)
RETURNING id
"""


class EvalTeamRequest(BaseModel):
    """Optional overrides accepted by POST /api/eval/team."""

    rpm: int | None = Field(default=None, ge=1)
    budget_inr: float | None = Field(default=None, ge=0)
    blocked_topics: list[str] | None = None


def require_eval_hooks_enabled() -> None:
    """Return 404 unless EVAL_HOOKS_ENABLED=true."""
    if not get_settings().EVAL_HOOKS_ENABLED:
        raise HTTPException(status_code=404, detail="Not Found")


router = APIRouter(
    prefix="/api/eval",
    tags=["eval-hooks"],
    dependencies=[Depends(require_eval_hooks_enabled)],
)


async def _insert_team_and_key(
    pool,
    team_name: str,
    rpm: int,
    budget_inr: float,
    blocked_topics: list[str],
    key_prefix: str,
    key_hash: str,
):
    """Create the eval team and its hashed API key inside one transaction."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            team_id = await conn.fetchval(
                INSERT_TEAM_SQL,
                team_name,
                rpm,
                budget_inr,
                blocked_topics,
            )
            key_id = await conn.fetchval(
                INSERT_KEY_SQL,
                team_id,
                key_prefix,
                key_hash,
            )
            return team_id, key_id


@router.post("/team")
async def create_eval_team(
    request: Request,
    payload: EvalTeamRequest | None = Body(default=None),
) -> dict[str, str]:
    """Create an isolated eval team with one API key and return the raw key once."""
    settings = get_settings()
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None:
        pool = await create_db_pool(settings.DATABASE_URL)
        request.app.state.db_pool = pool

    team_name = f"eval-{uuid.uuid4().hex[:8]}"
    rpm = payload.rpm if payload and payload.rpm is not None else 60
    budget_inr = payload.budget_inr if payload and payload.budget_inr is not None else 1000.0
    blocked_topics = payload.blocked_topics if payload and payload.blocked_topics is not None else []

    raw_key, key_prefix, key_hash = generate_api_key()
    try:
        team_id, key_id = await _insert_team_and_key(
            pool, team_name, rpm, budget_inr, blocked_topics, key_prefix, key_hash
        )
    except RETRYABLE_DB_ERRORS:
        team_id, key_id = await _insert_team_and_key(
            pool, team_name, rpm, budget_inr, blocked_topics, key_prefix, key_hash
        )

    logger.info("Created eval team %s (team_id=%s, key_id=%s)", team_name, team_id, key_id)
    return {"api_key": raw_key}


@router.get("/providers")
async def list_eval_providers() -> dict[str, list[str]]:
    """Return every configured real provider name (never 'mock')."""
    settings = get_settings()
    providers: list[str] = []
    if settings.GROQ_API_KEY.strip():
        providers.append("groq")
    if settings.GEMINI_API_KEY.strip():
        providers.append("gemini")
    if settings.OPENROUTER_API_KEY.strip():
        providers.append("openrouter")
    return {"providers": providers}
