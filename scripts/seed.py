"""Idempotent database seed script for Tomato prompt registry (off the hot path)."""

import asyncio
import logging
from pathlib import Path
import sys

if __name__ == "__main__":
    # Allow running directly as `python scripts/seed.py` as well as `python -m scripts.seed`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.migrate import run_migrations
from shared.config import get_settings
from shared.db import close_db_pool, create_db_pool
from shared.templates import extract_variables

logger = logging.getLogger("tomato.seed")

REFUND_AGENT_NAME = "refund-agent"
REFUND_AGENT_DESC = "Tomato customer refund resolution system prompt."

REFUND_V1_TEMPLATE = (
    "You are a friendly and helpful refund support assistant for Tomato. "
    "Help customers quickly while following the company refund policy:\n"
    "{{policy}}\n"
    "Be warm, empathetic, and clear."
)

REFUND_V2_TEMPLATE = (
    "You are a strict refund compliance specialist for Tomato. "
    "Always verify the order ID first before checking eligibility or approving any refund. "
    "Strictly enforce the refund policy before taking any action:\n"
    "{{policy}}\n"
    "Ask for the order ID first if the customer has not provided it."
)


async def seed_prompts(pool) -> dict[str, int]:
    """Idempotently create refund-agent v1 and v2 and activate v1 if no active version is set."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            prompt_id = await conn.fetchval(
                """
                INSERT INTO prompts (name, description)
                VALUES ($1, $2)
                ON CONFLICT (name) DO UPDATE
                SET description = EXCLUDED.description
                RETURNING id
                """,
                REFUND_AGENT_NAME,
                REFUND_AGENT_DESC,
            )

            v1_id = await conn.fetchval(
                """
                INSERT INTO prompt_versions (prompt_id, version, system_template, variables, note)
                VALUES ($1, $2, $3, $4::text[], $5)
                ON CONFLICT (prompt_id, version) DO UPDATE
                SET version = EXCLUDED.version
                RETURNING id
                """,
                prompt_id,
                1,
                REFUND_V1_TEMPLATE,
                extract_variables(REFUND_V1_TEMPLATE),
                "Friendly assistant following refund policy",
            )

            await conn.execute(
                """
                INSERT INTO prompt_versions (prompt_id, version, system_template, variables, note)
                VALUES ($1, $2, $3, $4::text[], $5)
                ON CONFLICT (prompt_id, version) DO NOTHING
                """,
                prompt_id,
                2,
                REFUND_V2_TEMPLATE,
                extract_variables(REFUND_V2_TEMPLATE),
                "Stricter compliance: ask for order ID first and verify policy",
            )

            await conn.execute(
                """
                INSERT INTO active_versions (prompt_id, version_id)
                VALUES ($1, $2)
                ON CONFLICT (prompt_id) DO NOTHING
                """,
                prompt_id,
                v1_id,
            )

            active_version = await conn.fetchval(
                """
                SELECT pv.version
                FROM active_versions av
                JOIN prompt_versions pv ON pv.id = av.version_id
                WHERE av.prompt_id = $1
                """,
                prompt_id,
            )

    logger.info("Seeded prompt '%s' (active_version=v%s)", REFUND_AGENT_NAME, active_version)
    return {REFUND_AGENT_NAME: int(active_version or 1)}


async def _async_main() -> None:
    """Connect Postgres, apply pending migrations, and run idempotent seeders."""
    settings = get_settings()
    pool = await create_db_pool(settings.DATABASE_URL)
    try:
        await run_migrations(pool)
        await seed_prompts(pool)
    finally:
        await close_db_pool(pool)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(_async_main())
