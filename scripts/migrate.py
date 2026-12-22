"""Applies numbered SQL migrations from migrations/*.sql in filename order; runs on gateway startup (off the hot path)."""

import asyncio
import logging
from pathlib import Path
import sys

import asyncpg

if __name__ == "__main__":
    # Allow running directly as `python scripts/migrate.py` as well as `python -m scripts.migrate`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.config import get_settings
from shared.db import close_db_pool, create_db_pool

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"
MIGRATION_LOCK_ID = 7461829
logger = logging.getLogger("tomato.migrate")


async def run_migrations(
    pool: asyncpg.Pool,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
) -> list[str]:
    """Apply pending *.sql migrations in filename order, tracked in schema_migrations."""
    sql_files = sorted(migrations_dir.glob("*.sql"), key=lambda path: path.name)
    newly_applied: list[str] = []

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", MIGRATION_LOCK_ID)
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            rows = await conn.fetch("SELECT version FROM schema_migrations")
            applied = {row["version"] for row in rows}

            for sql_file in sql_files:
                if sql_file.name in applied:
                    continue
                sql_text = sql_file.read_text(encoding="utf-8").strip()
                if sql_text:
                    await conn.execute(sql_text)
                await conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES ($1) "
                    "ON CONFLICT (version) DO NOTHING",
                    sql_file.name,
                )
                newly_applied.append(sql_file.name)

    if newly_applied:
        logger.info("Applied migrations: %s", ", ".join(newly_applied))
    return newly_applied


async def _async_main() -> None:
    """Create a temporary pool from Settings, run migrations, and close it."""
    settings = get_settings()
    pool = await create_db_pool(settings.DATABASE_URL)
    try:
        await run_migrations(pool)
    finally:
        await close_db_pool(pool)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(_async_main())
