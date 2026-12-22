"""Unit tests for Step 2 Render deployment readiness: Neon pool kwargs, Upstash rediss://, migrations, and render.yaml."""

from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from redis.asyncio.connection import SSLConnection

from gateway.main import app as gateway_app
from scripts.migrate import run_migrations
from shared.config import Settings, get_settings
from shared.db import create_db_pool
from shared.redis import create_redis_client


class FakeTx:
    """Async context manager stub for asyncpg transactions."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeMigrationConnection:
    """In-memory asyncpg connection stub recording SQL statements and applied migrations."""

    def __init__(self) -> None:
        self.executed: list[str] = []
        self.applied_versions: set[str] = set()

    def transaction(self) -> FakeTx:
        return FakeTx()

    async def execute(self, sql: str, *args) -> str:
        normalized = " ".join(sql.split())
        self.executed.append(normalized)
        if normalized.startswith("INSERT INTO schema_migrations") and args:
            self.applied_versions.add(args[0])
        return "OK"

    async def fetch(self, sql: str, *args) -> list[dict[str, str]]:
        return [{"version": version} for version in sorted(self.applied_versions)]


class FakeMigrationPool:
    """Pool stub returning a single FakeMigrationConnection across repeated migration runs."""

    def __init__(self) -> None:
        self.conn = FakeMigrationConnection()

    @asynccontextmanager
    async def acquire(self):
        yield self.conn

    async def fetchval(self, query: str, *args):
        return 1

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_create_db_pool_configures_neon_pool_and_ssl(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_db_pool sets min_size=1, max_size=5, statement_cache_size=0, and SSL for Neon."""
    captured: list[dict] = []

    async def fake_create_pool(**kwargs):
        captured.append(kwargs)
        return object()

    monkeypatch.setattr("shared.db.asyncpg.create_pool", fake_create_pool)

    await create_db_pool("postgresql://user:pass@ep-demo.aws.neon.tech/neondb")
    await create_db_pool(
        "postgresql://user:pass@ep-demo.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    )
    await create_db_pool("postgresql://postgres:postgres@postgres:5432/tomato")

    assert captured[0]["min_size"] == 1
    assert captured[0]["max_size"] == 5
    assert captured[0]["statement_cache_size"] == 0
    assert captured[0]["ssl"] == "require"

    assert "channel_binding" not in captured[1]["dsn"]
    assert "sslmode=require" in captured[1]["dsn"]
    assert "ssl" not in captured[1]

    assert "ssl" not in captured[2]


def test_create_redis_client_supports_upstash_rediss() -> None:
    """rediss:// URLs use SSLConnection with required TLS verification."""
    client = create_redis_client("rediss://default:secret@sgp.upstash.io:6379")
    assert client.connection_pool.connection_class is SSLConnection
    kwargs = client.connection_pool.connection_kwargs
    assert kwargs["ssl_cert_reqs"] == "required"
    assert kwargs["socket_keepalive"] is True
    assert kwargs["retry_on_timeout"] is True


@pytest.mark.asyncio
async def test_run_migrations_orders_and_is_idempotent(tmp_path: Path) -> None:
    """Migrations run sorted by filename and skipping already applied versions on re-run."""
    (tmp_path / "002_second.sql").write_text("SELECT 2;", encoding="utf-8")
    (tmp_path / "001_first.sql").write_text("SELECT 1;", encoding="utf-8")

    pool = FakeMigrationPool()
    first_run = await run_migrations(pool, migrations_dir=tmp_path)
    second_run = await run_migrations(pool, migrations_dir=tmp_path)

    assert first_run == ["001_first.sql", "002_second.sql"]
    assert second_run == []
    assert "SELECT 1;" in pool.conn.executed
    assert "SELECT 2;" in pool.conn.executed
    assert pool.conn.executed.index("SELECT 1;") < pool.conn.executed.index("SELECT 2;")


def test_initial_migration_contains_only_pgvector_extension() -> None:
    """migrations/001_init.sql contains only CREATE EXTENSION IF NOT EXISTS vector;."""
    init_sql = Path("migrations/001_init.sql").read_text(encoding="utf-8").strip()
    assert init_sql == "CREATE EXTENSION IF NOT EXISTS vector;"


@pytest.mark.asyncio
async def test_gateway_lifespan_runs_migrations_on_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gateway startup applies pending migrations once DB pool is initialized."""
    pool = FakeMigrationPool()
    seen_pools: list[object] = []

    class StubRedis:
        async def ping(self) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    async def fake_create_db_pool(url: str):
        return pool

    async def fake_run_migrations(target_pool):
        seen_pools.append(target_pool)
        return ["001_init.sql"]

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: StubRedis())
    monkeypatch.setattr("gateway.main.run_migrations", fake_run_migrations)
    get_settings.cache_clear()

    async with gateway_app.router.lifespan_context(gateway_app):
        assert seen_pools == [pool]


def test_render_yaml_declares_services_and_all_env_vars() -> None:
    """render.yaml defines both free Singapore Docker services and every env var from .env.example."""
    text = Path("render.yaml").read_text(encoding="utf-8")
    for required in (
        "name: tomato-gateway",
        "name: tomato-control",
        "dockerfilePath: ./Dockerfile.gateway",
        "dockerfilePath: ./Dockerfile.control",
        "plan: free",
        "region: singapore",
        "healthCheckPath: /health",
        "branch: main",
    ):
        assert required in text

    for env_var in Settings.model_fields:
        assert f"key: {env_var}" in text
