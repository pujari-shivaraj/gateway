"""Query Postgres traces for a load-test team and emit a Markdown overhead report (off the hot path)."""

import argparse
import asyncio
from datetime import timedelta
import math
from pathlib import Path
import sys
from typing import Any
from uuid import UUID

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.config import get_settings
from shared.db import close_db_pool, create_db_pool, fetch_with_retry, fetchrow_with_retry


def compute_percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (matching Postgres percentile_cont)."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def compute_overhead_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute request count, error rate, and p50/p95 overhead, TTFT, and total latency."""
    total = len(rows)
    errors = sum(
        1
        for r in rows
        if int(r.get("status_code") or 0) >= 400 or bool(r.get("error_code"))
    )
    error_rate_pct = round((errors / total) * 100.0, 2) if total > 0 else 0.0

    overheads = sorted(float(r["overhead_ms"]) for r in rows if r.get("overhead_ms") is not None)
    latencies = sorted(float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None)
    ttfts = sorted(float(r["ttft_ms"]) for r in rows if r.get("ttft_ms") is not None)

    return {
        "request_count": total,
        "error_count": errors,
        "error_rate_pct": error_rate_pct,
        "overhead_samples": len(overheads),
        "p50_overhead_ms": round(compute_percentile(overheads, 50.0), 2),
        "p95_overhead_ms": round(compute_percentile(overheads, 95.0), 2),
        "p50_ttft_ms": round(compute_percentile(ttfts, 50.0), 2),
        "p95_ttft_ms": round(compute_percentile(ttfts, 95.0), 2),
        "p50_latency_ms": round(compute_percentile(latencies, 50.0), 2),
        "p95_latency_ms": round(compute_percentile(latencies, 95.0), 2),
    }


def format_markdown_table(label: str, stats: dict[str, Any]) -> str:
    """Format computed overhead statistics as a Markdown table."""
    header = "| Run | Requests | Error Rate | Overhead p50 | Overhead p95 | TTFT p50 | Total p95 |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    row = (
        f"| {label} | {stats['request_count']} | {stats['error_rate_pct']:.2f}% | "
        f"{stats['p50_overhead_ms']:.2f} ms | {stats['p95_overhead_ms']:.2f} ms | "
        f"{stats['p50_ttft_ms']:.2f} ms | {stats['p95_latency_ms']:.2f} ms |"
    )
    return "\n".join((header, sep, row))


async def resolve_team_id(pool, team_ref: str) -> tuple[UUID, str] | None:
    """Resolve team UUID and name from either UUID string or exact team name (most recent)."""
    clean = team_ref.strip()
    try:
        tid = UUID(clean)
        row = await fetchrow_with_retry(pool, "SELECT id, name FROM teams WHERE id = $1", tid)
    except ValueError:
        row = await fetchrow_with_retry(
            pool,
            "SELECT id, name FROM teams WHERE name = $1 ORDER BY created_at DESC LIMIT 1",
            clean,
        )
    if row is None:
        return None
    return row["id"], str(row["name"])


async def fetch_team_overhead_report(
    pool,
    team_ref: str,
    *,
    minutes: int = 30,
    label: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Query traces for team_ref within lookback minutes and return (stats, markdown_table)."""
    resolved = await resolve_team_id(pool, team_ref)
    if resolved is None:
        raise LookupError(f"Team '{team_ref}' not found.")
    team_id, team_name = resolved

    if minutes > 0:
        rows = await fetch_with_retry(
            pool,
            """
            SELECT status_code, error_code, overhead_ms, ttft_ms, latency_ms
            FROM traces
            WHERE team_id = $1 AND ts >= NOW() - $2::interval
            ORDER BY ts ASC
            """,
            team_id,
            timedelta(minutes=minutes),
        )
    else:
        rows = await fetch_with_retry(
            pool,
            """
            SELECT status_code, error_code, overhead_ms, ttft_ms, latency_ms
            FROM traces
            WHERE team_id = $1
            ORDER BY ts ASC
            """,
            team_id,
        )

    stats = compute_overhead_stats([dict(r) for r in rows])
    table = format_markdown_table(label or team_name, stats)
    return stats, table


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    dsn = args.database_url.strip() if args.database_url else settings.DATABASE_URL
    pool = await create_db_pool(dsn)
    try:
        try:
            _stats, table = await fetch_team_overhead_report(
                pool,
                args.team,
                minutes=args.minutes,
                label=args.label,
            )
        except LookupError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(table)
        return 0
    finally:
        await close_db_pool(pool)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute gateway overhead p50/p95 Markdown table from Postgres traces."
    )
    parser.add_argument("--team", required=True, help="Team name or UUID used in the load test")
    parser.add_argument(
        "--minutes",
        type=int,
        default=30,
        help="Lookback window in minutes (0 = all traces for this team; default: 30)",
    )
    parser.add_argument("--label", default=None, help="Row label in the Markdown table")
    parser.add_argument(
        "--database-url",
        default="",
        help="Override DATABASE_URL (e.g. local docker-compose Postgres)",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
