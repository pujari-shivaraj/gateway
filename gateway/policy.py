"""Blocked-topic guardrail via whole-word matching and embedding similarity (hot path)."""

from collections.abc import Awaitable, Callable
import re
from typing import Any

import httpx

from gateway.errors import GatewayError
from shared.config import GUARDRAIL_CONFIG, Settings
from shared.embeddings import cosine_similarity, embed
from shared.models import Team

EmbedFn = Callable[..., Awaitable[list[list[float]] | None]]


def extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    """Return text from the latest role=='user' message (handles str or content-part lists)."""
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
            return "\n".join(parts)
        return ""
    return ""


def _topic_matches_whole_word(text: str, topic: str) -> bool:
    """Return True if topic appears as a case-insensitive whole word/phrase in text."""
    tokens = topic.strip().split()
    if not tokens:
        return False
    phrase_pattern = r"\s+".join(re.escape(tok) for tok in tokens)
    return bool(re.search(rf"(?<!\w){phrase_pattern}(?!\w)", text, re.IGNORECASE))


async def check_blocked_topics(
    messages: list[dict[str, Any]],
    team: Team,
    *,
    http_client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
    embed_fn: EmbedFn | None = None,
    threshold: float | None = None,
) -> None:
    """Enforce team.blocked_topics by keyword first, then cosine similarity >= 0.80 if embeddings work."""
    topics = [t.strip() for t in team.blocked_topics if t and t.strip()]
    if not topics:
        return

    user_text = extract_last_user_text(messages).strip()
    if not user_text:
        return

    for topic in topics:
        if _topic_matches_whole_word(user_text, topic):
            raise GatewayError(
                status_code=400,
                message=f"Message blocked by content policy: matches restricted topic '{topic}'.",
                error_type="invalid_request_error",
                code="content_policy_violation",
            )

    active_embed = embed_fn or embed
    sim_threshold = (
        GUARDRAIL_CONFIG.blocked_topic_similarity_threshold
        if threshold is None
        else threshold
    )

    vectors = await active_embed([user_text, *topics], http_client=http_client, settings=settings)
    if vectors is None or len(vectors) != 1 + len(topics):
        return

    user_vec = vectors[0]
    for topic, topic_vec in zip(topics, vectors[1:]):
        if cosine_similarity(user_vec, topic_vec) >= sim_threshold:
            raise GatewayError(
                status_code=400,
                message=f"Message blocked by content policy: similar to restricted topic '{topic}'.",
                error_type="invalid_request_error",
                code="content_policy_violation",
            )
