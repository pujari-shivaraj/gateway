"""CLI tool to create a Tomato team and API key and print the raw key once (off the hot path)."""

import argparse
import asyncio
from pathlib import Path
import sys

if __name__ == "__main__":
    # Allow running directly as `python scripts/create_team.py` as well as `python -m scripts.create_team`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.migrate import run_migrations
from shared.config import get_settings
from shared.db import close_db_pool, create_db_pool
from shared.keys import generate_api_key

VALID_POLICIES = ("cheapest", "fastest", "best_quality", "mock")


async def create_team_with_key(
    pool,
    name: str,
    *,
    policy: str = "cheapest",
    rpm: int = 60,
    budget_inr: float = 1000.0,
    budget_tokens: int = 2_000_000,
) -> tuple[str, str]:
    """Insert a team and hashed API key in Postgres and return (team_id, raw_api_key)."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Team name must not be empty.")
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported policy '{policy}'. Expected one of {VALID_POLICIES}.")

    raw_key, key_prefix, key_hash = generate_api_key()
    async with pool.acquire() as conn:
        async with conn.transaction():
            team_id = await conn.fetchval(
                """
                INSERT INTO teams (name, policy, rpm, budget_inr, budget_tokens)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id
                """,
                clean_name,
                policy,
                int(rpm),
                float(budget_inr),
                int(budget_tokens),
            )
            await conn.execute(
                """
                INSERT INTO api_keys (team_id, key_prefix, key_hash)
                VALUES ($1, $2, $3)
                """,
                team_id,
                key_prefix,
                key_hash,
            )
    return str(team_id), raw_key


async def _async_main(args: argparse.Namespace) -> None:
    settings = get_settings()
    pool = await create_db_pool(settings.DATABASE_URL)
    try:
        await run_migrations(pool)
        _team_id, raw_key = await create_team_with_key(
            pool,
            args.name,
            policy=args.policy,
            rpm=args.rpm,
            budget_inr=args.budget_inr,
            budget_tokens=args.budget_tokens,
        )
        print(raw_key)
    finally:
        await close_db_pool(pool)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create a Tomato AI team and print one API key.")
    parser.add_argument("name", help="Team name (e.g. eval-runner or refund-agent)")
    parser.add_argument(
        "--policy",
        choices=VALID_POLICIES,
        default="cheapest",
        help="Routing policy for this team (default: cheapest)",
    )
    parser.add_argument("--rpm", type=int, default=60, help="Requests per minute limit")
    parser.add_argument("--budget-inr", type=float, default=1000.0, help="Monthly INR budget")
    parser.add_argument("--budget-tokens", type=int, default=2_000_000, help="Monthly token budget")
    args = parser.parse_args(argv)
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
