"""Gemini OpenAI-compatible embeddings client with 800ms timeout and 500-entry LRU cache (hot path)."""

import asyncio
from collections import OrderedDict
import logging
import math

import httpx

from shared.config import GUARDRAIL_CONFIG, Settings, get_settings

logger = logging.getLogger(__name__)

GEMINI_EMBEDDINGS_URL = "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"

# Bounded in-process LRU cache keyed by (model, text, dimensions) to curb repeated calls.
_EMBED_CACHE: OrderedDict[tuple[str, str, int], list[float]] = OrderedDict()


def clear_embed_cache() -> None:
    """Clear the process-local embedding LRU cache (used in tests)."""
    _EMBED_CACHE.clear()


def _cache_get(key: tuple[str, str, int]) -> list[float] | None:
    vec = _EMBED_CACHE.get(key)
    if vec is not None:
        _EMBED_CACHE.move_to_end(key)
    return vec


def _cache_put(key: tuple[str, str, int], vector: list[float], max_entries: int) -> None:
    _EMBED_CACHE[key] = vector
    _EMBED_CACHE.move_to_end(key)
    while len(_EMBED_CACHE) > max(1, max_entries):
        _EMBED_CACHE.popitem(last=False)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors; return 0.0 on degenerate input."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


async def _fetch_embeddings(
    url: str,
    api_key: str,
    model: str,
    inputs: list[str],
    dimensions: int,
    timeout_s: float,
    http_client: httpx.AsyncClient | None,
) -> list[list[float]] | None:
    """Execute one POST /embeddings request within timeout_s; return ordered vectors or None."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "input": inputs,
        "dimensions": dimensions,
    }
    req_timeout = httpx.Timeout(timeout_s)

    try:
        async with asyncio.timeout(timeout_s):
            if http_client is not None:
                resp = await http_client.post(url, headers=headers, json=payload, timeout=req_timeout)
            else:
                async with httpx.AsyncClient(timeout=req_timeout) as client:
                    resp = await client.post(url, headers=headers, json=payload, timeout=req_timeout)
    except (httpx.HTTPError, TimeoutError, asyncio.TimeoutError) as exc:
        logger.warning("Gemini embeddings call failed (%s); continuing without vectors", type(exc).__name__)
        return None

    if resp.status_code >= 400:
        logger.warning("Gemini embeddings returned HTTP %s; continuing without vectors", resp.status_code)
        return None

    try:
        body = resp.json()
        raw_items = body.get("data")
        if not isinstance(raw_items, list) or len(raw_items) != len(inputs):
            return None
        ordered = sorted(
            raw_items,
            key=lambda item: item.get("index", 0) if isinstance(item, dict) else 0,
        )
        vectors: list[list[float]] = []
        for item in ordered:
            vec = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vec, list) or not vec:
                return None
            vectors.append([float(x) for x in vec])
        return vectors
    except (ValueError, TypeError, AttributeError) as exc:
        logger.warning("Malformed Gemini embeddings payload (%s)", type(exc).__name__)
        return None


async def embed(
    texts: list[str],
    *,
    http_client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
    timeout_s: float | None = None,
) -> list[list[float]] | None:
    """Embed texts via Gemini OpenAI-compat /embeddings (768d, 800ms timeout, 500-item LRU) or return None."""
    if not texts:
        return []

    cfg_settings = settings or get_settings()
    model = cfg_settings.GEMINI_EMBED_MODEL.strip() or "gemini-embedding-001"
    dimensions = GUARDRAIL_CONFIG.embed_dimensions
    resolved_timeout = timeout_s if timeout_s is not None else GUARDRAIL_CONFIG.embed_timeout_seconds
    max_entries = GUARDRAIL_CONFIG.embed_cache_max_entries

    resolved: dict[str, list[float]] = {}
    missing: list[str] = []
    seen_missing: set[str] = set()

    for text in texts:
        cached = _cache_get((model, text, dimensions))
        if cached is not None:
            resolved[text] = cached
        elif text not in seen_missing:
            seen_missing.add(text)
            missing.append(text)

    if missing:
        api_key = cfg_settings.GEMINI_API_KEY.strip()
        if not api_key:
            return None

        fetched = await _fetch_embeddings(
            GEMINI_EMBEDDINGS_URL,
            api_key,
            model,
            missing,
            dimensions,
            resolved_timeout,
            http_client,
        )
        if fetched is None or len(fetched) != len(missing):
            return None

        for text, vec in zip(missing, fetched):
            _cache_put((model, text, dimensions), vec, max_entries)
            resolved[text] = vec

    return [resolved[text] for text in texts]
