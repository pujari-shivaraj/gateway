"""Per-team pgvector semantic cache with entity guard and SSE replay (on hot path for lookup, background for store/hits)."""

from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
import re
from typing import Any
from uuid import UUID

import asyncpg
import httpx

from gateway.policy import extract_last_user_text
from shared.config import Settings
from shared.db import RETRYABLE_DB_ERRORS, fetchrow_with_retry
from shared.embeddings import embed
from shared.models import Team

logger = logging.getLogger(__name__)

# Matches numbers and ID-like alphanumeric tokens (e.g. 1042, ORD-1042, v2, sku_99).
ENTITY_PATTERN = re.compile(r"\b(?:[A-Za-z]+[-_])*[A-Za-z]*\d[\w-]*\b")
SSE_REPLAY_CHUNK_CHARS = 20

CACHE_LOOKUP_SQL = """
SELECT
    id,
    entities,
    response,
    1 - (embedding <=> $3::vector) AS similarity
FROM cache_entries
WHERE team_id = $1
  AND exact_hash = $2
  AND expires_at > NOW()
ORDER BY embedding <=> $3::vector ASC, created_at DESC
LIMIT 1
"""

CACHE_INSERT_SQL = """
INSERT INTO cache_entries (
    team_id,
    exact_hash,
    embedding,
    entities,
    response,
    expires_at
) VALUES ($1, $2, $3::vector, $4::text[], $5::jsonb, $6)
"""

CACHE_INCREMENT_HITS_SQL = """
UPDATE cache_entries
SET hits = hits + 1
WHERE id = $1
"""

EmbedFn = Callable[..., Awaitable[list[list[float]] | None]]


@dataclass
class CacheHit:
    """Matched cached completion entry."""

    entry_id: UUID | str
    response: dict[str, Any]
    similarity: float


@dataclass
class CacheLookupResult:
    """Outcome of semantic cache eligibility + lookup check."""

    eligible: bool
    exact_hash: str | None = None
    entities: list[str] | None = None
    embedding: list[float] | None = None
    hit: CacheHit | None = None


def extract_entities(text: str) -> list[str]:
    """Return sorted unique lowercase numbers and ID-like tokens from text."""
    if not text:
        return []
    return sorted({match.group(0).lower() for match in ENTITY_PATTERN.finditer(text)})


def _last_user_index(messages: list[dict[str, Any]]) -> int | None:
    """Return index of the final message with role=='user', or None."""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, dict) and msg.get("role") == "user":
            return idx
    return None


def is_cache_eligible(
    raw_payload: dict[str, Any],
    team: Team,
    *,
    cache_header: str | None = None,
    chaos_active: bool = False,
) -> bool:
    """Check strict eligibility: no tools/tool messages, n==1, temp<=0.3, no opt-out header, valid TTL."""
    if chaos_active:
        return False
    if (cache_header or "").strip().lower() == "off":
        return False
    if team.cache_ttl_s <= 0:
        return False
    if raw_payload.get("tools") or raw_payload.get("functions"):
        return False

    raw_n = raw_payload.get("n")
    if raw_n is not None and raw_n != 1:
        return False

    temp = raw_payload.get("temperature")
    if temp is not None:
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or float(temp) > 0.3:
            return False

    messages = raw_payload.get("messages") or []
    if not isinstance(messages, list) or not messages:
        return False
    for msg in messages:
        if isinstance(msg, dict) and (msg.get("role") == "tool" or msg.get("tool_calls")):
            return False

    return bool(extract_last_user_text(messages).strip())


def compute_exact_hash(
    raw_payload: dict[str, Any],
    *,
    prompt_name: str | None = None,
    prompt_version: int | None = None,
) -> str:
    """Compute SHA-256 of canonical JSON excluding only the last user message."""
    messages = raw_payload.get("messages") or []
    last_idx = _last_user_index(messages)
    prefix_messages = [m for i, m in enumerate(messages) if i != last_idx]

    canonical = {
        "model": raw_payload.get("model", "auto"),
        "messages": prefix_messages,
        "tools": raw_payload.get("tools"),
        "temperature": raw_payload.get("temperature"),
        "top_p": raw_payload.get("top_p"),
        "max_tokens": raw_payload.get("max_tokens"),
        "response_format": raw_payload.get("response_format"),
        "prompt_name": prompt_name,
        "prompt_version": prompt_version,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def format_pgvector(vector: list[float]) -> str:
    """Format a float list into pgvector textual literal '[x1,x2,...]'."""
    return "[" + ",".join(f"{float(v):.10g}" for v in vector) + "]"


async def lookup_cache(
    db_pool,
    team: Team,
    raw_payload: dict[str, Any],
    *,
    cache_header: str | None = None,
    chaos_active: bool = False,
    prompt_name: str | None = None,
    prompt_version: int | None = None,
    http_client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
    embed_fn: EmbedFn | None = None,
) -> CacheLookupResult:
    """Check eligibility and query pgvector cache; never raises on embedding or DB failures."""
    if not is_cache_eligible(
        raw_payload,
        team,
        cache_header=cache_header,
        chaos_active=chaos_active,
    ):
        return CacheLookupResult(eligible=False)

    messages = raw_payload.get("messages") or []
    last_user_text = extract_last_user_text(messages).strip()
    exact_hash = compute_exact_hash(
        raw_payload,
        prompt_name=prompt_name,
        prompt_version=prompt_version,
    )
    entities = extract_entities(last_user_text)

    active_embed = embed_fn or embed
    vectors = await active_embed([last_user_text], http_client=http_client, settings=settings)
    if not vectors or not vectors[0]:
        return CacheLookupResult(
            eligible=True,
            exact_hash=exact_hash,
            entities=entities,
            embedding=None,
            hit=None,
        )

    vec = vectors[0]
    if db_pool is None:
        return CacheLookupResult(
            eligible=True,
            exact_hash=exact_hash,
            entities=entities,
            embedding=vec,
            hit=None,
        )

    try:
        row = await fetchrow_with_retry(
            db_pool,
            CACHE_LOOKUP_SQL,
            team.id,
            exact_hash,
            format_pgvector(vec),
        )
    except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
        logger.warning("Semantic cache DB lookup skipped: %s", type(exc).__name__)
        return CacheLookupResult(
            eligible=True,
            exact_hash=exact_hash,
            entities=entities,
            embedding=vec,
            hit=None,
        )

    if row is None:
        return CacheLookupResult(
            eligible=True,
            exact_hash=exact_hash,
            entities=entities,
            embedding=vec,
            hit=None,
        )

    row_map = dict(row)
    raw_sim = row_map.get("similarity")
    similarity = float(raw_sim) if raw_sim is not None else -1.0
    stored_entities = sorted({str(e).lower() for e in (row_map.get("entities") or [])})
    if not math.isfinite(similarity) or similarity < team.cache_threshold or stored_entities != entities:
        return CacheLookupResult(
            eligible=True,
            exact_hash=exact_hash,
            entities=entities,
            embedding=vec,
            hit=None,
        )

    raw_resp = row_map.get("response")
    if isinstance(raw_resp, str):
        try:
            parsed_resp = json.loads(raw_resp)
        except ValueError:
            parsed_resp = None
    elif isinstance(raw_resp, dict):
        parsed_resp = deepcopy(raw_resp)
    else:
        parsed_resp = None

    if not isinstance(parsed_resp, dict):
        return CacheLookupResult(
            eligible=True,
            exact_hash=exact_hash,
            entities=entities,
            embedding=vec,
            hit=None,
        )

    return CacheLookupResult(
        eligible=True,
        exact_hash=exact_hash,
        entities=entities,
        embedding=vec,
        hit=CacheHit(
            entry_id=row_map["id"],
            response=parsed_resp,
            similarity=similarity,
        ),
    )


def should_store_response(response: dict[str, Any] | None) -> bool:
    """Return True iff completion has finish_reason=='stop' and no tool_calls."""
    if not isinstance(response, dict):
        return False
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return False
    first = choices[0]
    if first.get("finish_reason") != "stop":
        return False
    msg = first.get("message") or {}
    if msg.get("tool_calls"):
        return False
    return True


async def store_cache_entry(
    db_pool,
    *,
    team_id: UUID | str,
    exact_hash: str,
    embedding: list[float],
    entities: list[str],
    response: dict[str, Any],
    ttl_s: int,
) -> None:
    """Persist a cacheable response in background task with expires_at = now + ttl_s."""
    if db_pool is None or not embedding or ttl_s <= 0 or not should_store_response(response):
        return

    expires_at = datetime.now(timezone.utc) + timedelta(seconds=int(ttl_s))
    payload_json = json.dumps(response)
    vec_literal = format_pgvector(embedding)

    try:
        try:
            await db_pool.execute(
                CACHE_INSERT_SQL,
                team_id,
                exact_hash,
                vec_literal,
                entities,
                payload_json,
                expires_at,
            )
        except RETRYABLE_DB_ERRORS:
            await db_pool.execute(
                CACHE_INSERT_SQL,
                team_id,
                exact_hash,
                vec_literal,
                entities,
                payload_json,
                expires_at,
            )
    except Exception as exc:
        logger.warning("Semantic cache store skipped for team=%s: %s", team_id, type(exc).__name__)


async def increment_cache_hit(db_pool, entry_id: UUID | str) -> None:
    """Increment hit counter for cached entry in background task; never raise."""
    if db_pool is None:
        return
    try:
        try:
            await db_pool.execute(CACHE_INCREMENT_HITS_SQL, entry_id)
        except RETRYABLE_DB_ERRORS:
            await db_pool.execute(CACHE_INCREMENT_HITS_SQL, entry_id)
    except Exception as exc:
        logger.warning("Semantic cache hit increment skipped: %s", type(exc).__name__)
