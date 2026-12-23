"""Async Redis Streams consumer worker flushing trace batches to Postgres (off the hot path)."""

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
import signal
import socket
import time
from typing import Any
from uuid import UUID

import asyncpg
from redis.exceptions import RedisError, ResponseError

from scripts.migrate import run_migrations
from shared.config import get_settings
from shared.db import close_db_pool, create_db_pool
from shared.pii import redact
from shared.redis import close_redis_client, create_redis_client

TRACE_STREAM = "traces"
TRACE_GROUP = "trace-writers"
READ_BATCH_SIZE = 100
# Blocking for 30,000 ms (30 s) keeps idle XREADGROUP polling to ~2 Redis commands/minute
# (~86,400/month), keeping background trace consumption well within Upstash's 500K/mo limit.
READ_BLOCK_MS = 30_000
CLAIM_MIN_IDLE_MS = 60_000
HEARTBEAT_INTERVAL_SECONDS = 60.0

logger = logging.getLogger("tomato.worker")

INSERT_TRACE_SQL = """
INSERT INTO traces (
    request_id, ts, team_id, key_id, session_id, policy,
    model_requested, provider, model_used, status_code, error_code,
    stream, tokens_in, tokens_out, usage_estimated, cost_inr,
    latency_ms, ttft_ms, provider_ms, overhead_ms, cache_hit,
    fallbacks, chaos, redactions, schema_repaired,
    prompt_name, prompt_version, prompt_preview, response_preview
) VALUES (
    $1, $2, $3, $4, $5, $6,
    $7, $8, $9, $10, $11,
    $12, $13, $14, $15, $16,
    $17, $18, $19, $20, $21,
    $22, $23, $24::jsonb, $25,
    $26, $27, $28, $29
)
ON CONFLICT (request_id) DO NOTHING
"""


def _default_consumer_name() -> str:
    return f"worker-{socket.gethostname()}-{os.getpid()}"


def _parse_ts(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _parse_uuid(raw_id: Any) -> UUID | None:
    if raw_id is None or raw_id == "":
        return None
    if isinstance(raw_id, UUID):
        return raw_id
    try:
        return UUID(str(raw_id))
    except (ValueError, TypeError):
        return None


def _parse_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _parse_optional_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


def _parse_entry_to_row(msg_id: str, fields: Any) -> tuple[Any, ...] | None:
    """Convert one Redis stream (msg_id, fields) entry into an INSERT_TRACE_SQL tuple."""
    try:
        if isinstance(fields, dict) and "payload" in fields:
            event = json.loads(fields["payload"])
        elif isinstance(fields, dict):
            event = dict(fields)
        else:
            return None
        request_id = str(event["request_id"])
    except (TypeError, ValueError, KeyError) as exc:
        logger.warning("Skipping invalid trace entry id=%s (%s)", msg_id, type(exc).__name__)
        return None

    redactions = event.get("redactions") or {}
    if isinstance(redactions, str):
        try:
            redactions = json.loads(redactions)
        except ValueError:
            redactions = {}
    redactions_json = json.dumps(redactions if isinstance(redactions, dict) else {})

    prompt_preview = redact(str(event.get("prompt_preview") or ""))[0][:300]
    response_preview = redact(str(event.get("response_preview") or ""))[0][:300]

    return (
        request_id,
        _parse_ts(event.get("ts")),
        _parse_uuid(event.get("team_id")),
        _parse_uuid(event.get("key_id")),
        event.get("session_id"),
        event.get("policy"),
        str(event.get("model_requested") or ""),
        str(event.get("provider") or ""),
        str(event.get("model_used") or ""),
        int(event.get("status_code") or 500),
        event.get("error_code"),
        bool(event.get("stream", False)),
        int(event.get("tokens_in") or 0),
        int(event.get("tokens_out") or 0),
        bool(event.get("usage_estimated", False)),
        float(event.get("cost_inr") or 0.0),
        _parse_optional_float(event.get("latency_ms")),
        _parse_optional_float(event.get("ttft_ms")),
        _parse_optional_float(event.get("provider_ms")),
        _parse_optional_float(event.get("overhead_ms")),
        event.get("cache_hit") if isinstance(event.get("cache_hit"), bool) else None,
        int(event.get("fallbacks") or 0),
        bool(event.get("chaos", False)),
        redactions_json,
        bool(event.get("schema_repaired", False)),
        event.get("prompt_name"),
        _parse_optional_int(event.get("prompt_version")),
        prompt_preview,
        response_preview,
    )


async def ensure_consumer_group(redis_client) -> None:
    """Create the trace-writers consumer group (with MKSTREAM) if it does not yet exist."""
    try:
        await redis_client.xgroup_create(TRACE_STREAM, TRACE_GROUP, id="0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


async def flush_entries(
    redis_client,
    db_pool,
    entries: list[tuple[str, dict[str, Any]]],
    *,
    stop_event: asyncio.Event | None = None,
    sleep_fn=asyncio.sleep,
    min_backoff_s: float = 1.0,
    max_backoff_s: float = 30.0,
) -> int:
    """Insert a batch of stream entries with one executemany, retry DB errors with backoff, then XACK."""
    if not entries:
        return 0

    rows: list[tuple[Any, ...]] = []
    ack_ids: list[str] = []
    for msg_id, fields in entries:
        ack_ids.append(msg_id)
        row = _parse_entry_to_row(msg_id, fields)
        if row is not None:
            rows.append(row)

    if rows:
        backoff = max(0.0, min_backoff_s)
        while stop_event is None or not stop_event.is_set():
            try:
                await db_pool.executemany(INSERT_TRACE_SQL, rows)
                break
            except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
                logger.warning(
                    "Worker Postgres batch insert failed (%s); keeping pending and retrying in %.1fs",
                    type(exc).__name__,
                    backoff,
                )
                await sleep_fn(backoff)
                backoff = min(max_backoff_s, max(0.01, backoff * 2) if backoff > 0 else 0.0)
        else:
            # Stopped while waiting for DB recovery; do not XACK uncommitted rows.
            return 0

    await redis_client.xack(TRACE_STREAM, TRACE_GROUP, *ack_ids)
    return len(rows)


async def reclaim_stale_messages(
    redis_client,
    db_pool,
    consumer_name: str,
    *,
    min_idle_ms: int = CLAIM_MIN_IDLE_MS,
    stop_event: asyncio.Event | None = None,
    sleep_fn=asyncio.sleep,
    min_backoff_s: float = 1.0,
) -> int:
    """On worker startup, XAUTOCLAIM messages idle > 60s and flush them cleanly."""
    reclaimed_total = 0
    cursor = "0-0"

    while stop_event is None or not stop_event.is_set():
        res = await redis_client.xautoclaim(
            TRACE_STREAM,
            TRACE_GROUP,
            consumer_name,
            min_idle_time=min_idle_ms,
            start_id=cursor,
            count=READ_BATCH_SIZE,
        )
        next_cursor = res[0]
        claimed_entries = res[1] if len(res) > 1 else []
        if claimed_entries:
            reclaimed_total += await flush_entries(
                redis_client,
                db_pool,
                claimed_entries,
                stop_event=stop_event,
                sleep_fn=sleep_fn,
                min_backoff_s=min_backoff_s,
            )
        if not claimed_entries or next_cursor == "0-0":
            break
        cursor = next_cursor

    return reclaimed_total


async def consume_once(
    redis_client,
    db_pool,
    consumer_name: str,
    *,
    block_ms: int = READ_BLOCK_MS,
    stop_event: asyncio.Event | None = None,
    sleep_fn=asyncio.sleep,
    min_backoff_s: float = 1.0,
) -> int:
    """Execute one XREADGROUP COUNT 100 BLOCK 30000 cycle and flush any received batch."""
    streams = await redis_client.xreadgroup(
        groupname=TRACE_GROUP,
        consumername=consumer_name,
        streams={TRACE_STREAM: ">"},
        count=READ_BATCH_SIZE,
        block=block_ms,
    )
    if not streams:
        return 0

    inserted = 0
    for _stream_name, entries in streams:
        inserted += await flush_entries(
            redis_client,
            db_pool,
            entries,
            stop_event=stop_event,
            sleep_fn=sleep_fn,
            min_backoff_s=min_backoff_s,
        )
    return inserted


async def _connect_backends_with_retry(stop_event: asyncio.Event) -> tuple[Any, Any]:
    """Connect Postgres (running migrations) and blocking Redis with backoff until ready or stopped."""
    settings = get_settings()
    backoff = 1.0
    while not stop_event.is_set():
        pool = None
        redis_client = None
        try:
            pool = await create_db_pool(settings.DATABASE_URL)
            await run_migrations(pool)
            # Socket timeout exceeds READ_BLOCK_MS (30 s) so idle blocks do not trigger false timeouts.
            redis_client = create_redis_client(settings.REDIS_URL, socket_timeout=35.0)
            await redis_client.ping()
            return pool, redis_client
        except Exception as exc:
            logger.warning("Worker startup connection failed (%s); retrying in %.1fs", type(exc).__name__, backoff)
            await close_redis_client(redis_client)
            await close_db_pool(pool)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=backoff)
            except TimeoutError:
                pass
            backoff = min(30.0, backoff * 2)
    return None, None


async def run_worker(
    interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
    stop_event: asyncio.Event | None = None,
    *,
    redis_client=None,
    db_pool=None,
    consumer_name: str | None = None,
    connect_backends: bool = False,
    block_ms: int = READ_BLOCK_MS,
    sleep_fn=asyncio.sleep,
    min_backoff_s: float = 1.0,
    max_iterations: int | None = None,
) -> None:
    """Run trace stream worker (or heartbeat-only loop when backends are absent in scaffold tests)."""
    event = stop_event or asyncio.Event()
    owns_clients = False

    if connect_backends and (redis_client is None or db_pool is None):
        db_pool, redis_client = await _connect_backends_with_retry(event)
        owns_clients = True
        if event.is_set():
            await close_redis_client(redis_client)
            await close_db_pool(db_pool)
            return

    if redis_client is None or db_pool is None:
        while not event.is_set():
            logger.info("worker alive")
            try:
                await asyncio.wait_for(event.wait(), timeout=interval_seconds)
            except TimeoutError:
                continue
        return

    consumer = consumer_name or _default_consumer_name()
    last_heartbeat = 0.0
    iterations = 0

    try:
        await ensure_consumer_group(redis_client)
        await reclaim_stale_messages(
            redis_client,
            db_pool,
            consumer,
            stop_event=event,
            sleep_fn=sleep_fn,
            min_backoff_s=min_backoff_s,
        )

        while not event.is_set():
            now = time.monotonic()
            if (now - last_heartbeat) >= interval_seconds:
                logger.info("worker alive")
                last_heartbeat = now

            try:
                await consume_once(
                    redis_client,
                    db_pool,
                    consumer,
                    block_ms=block_ms,
                    stop_event=event,
                    sleep_fn=sleep_fn,
                    min_backoff_s=min_backoff_s,
                )
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning("Worker Redis read error (%s); reconnecting after backoff", type(exc).__name__)
                await sleep_fn(min_backoff_s)
                if not event.is_set():
                    try:
                        await ensure_consumer_group(redis_client)
                    except (RedisError, OSError, TimeoutError):
                        pass

            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                break
    finally:
        if owns_clients:
            await close_redis_client(redis_client)
            await close_db_pool(db_pool)


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    """Register SIGINT/SIGTERM handlers to stop the worker loop cleanly when supported."""
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass


async def _async_main() -> None:
    """Initialize signal handlers and run the Redis Streams -> Postgres worker loop."""
    stop_event = asyncio.Event()
    _install_signal_handlers(stop_event)
    await run_worker(stop_event=stop_event, connect_backends=True)


def main() -> None:
    """Configure logging and run the background worker process."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(_async_main())
    except KeyboardInterrupt:
        logger.info("worker stopped")


if __name__ == "__main__":
    main()
