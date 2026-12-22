"""Unit tests for Step 1 scaffold: config, DB retry, gateway/control /health, Jinja2 page, and worker heartbeat (no live LLM calls)."""

import asyncio
import logging

import asyncpg
import httpx
import pytest

from control.main import app as control_app
from gateway.main import app as gateway_app
from shared.config import Settings, get_settings
from shared.db import create_db_pool, fetchval_with_retry, sanitize_database_url
from shared.redis import create_redis_client
from worker.main import run_worker


class FakePool:
    """Minimal asyncpg Pool stub for testing /health and shutdown cleanup."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.queries: list[str] = []
        self.closed = False

    async def fetchval(self, query: str, *args):
        self.queries.append(query)
        if self.fail_with is not None:
            raise self.fail_with
        return 1

    async def close(self) -> None:
        self.closed = True


class FakeRedis:
    """Minimal redis.asyncio stub for testing /health and shutdown cleanup."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.pinged = False
        self.closed = False

    async def ping(self) -> bool:
        self.pinged = True
        if self.fail_with is not None:
            raise self.fail_with
        return True

    async def aclose(self) -> None:
        self.closed = True


async def _noop_migrations(pool) -> list[str]:
    """Stub migration runner for isolated /health tests."""
    return []


def test_settings_has_all_required_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings exposes every env var from AGENTS.md with safe defaults and env overrides."""
    expected_fields = {
        "DATABASE_URL",
        "REDIS_URL",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GROQ_MODELS",
        "GEMINI_MODELS",
        "OPENROUTER_MODELS",
        "GEMINI_EMBED_MODEL",
        "USD_INR_RATE",
        "EVAL_HOOKS_ENABLED",
        "ADMIN_TOKEN",
        "GATEWAY_URL",
        "MOCK_DELAY_MS",
        "PORT",
    }
    assert expected_fields.issubset(set(Settings.model_fields.keys()))

    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    monkeypatch.setenv("PORT", "9000")
    settings = Settings(_env_file=None)
    assert settings.EVAL_HOOKS_ENABLED is True
    assert settings.PORT == 9000


@pytest.mark.asyncio
async def test_create_db_pool_retries_once_on_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_db_pool retries once after a transient connection error and succeeds."""
    attempts = 0
    fake_pool = FakePool()

    async def fake_create_pool(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("temporary network glitch")
        return fake_pool

    monkeypatch.setattr("shared.db.asyncpg.create_pool", fake_create_pool)
    pool = await create_db_pool("postgresql://postgres:postgres@localhost:5432/tomato")
    assert pool is fake_pool
    assert attempts == 2


@pytest.mark.asyncio
async def test_fetchval_with_retry_recovers_after_one_error() -> None:
    """fetchval_with_retry retries once on transient connection error before succeeding."""
    calls = 0

    class FlakyPool:
        async def fetchval(self, query: str, *args):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise asyncpg.ConnectionDoesNotExistError("connection closed")
            return 1

    result = await fetchval_with_retry(FlakyPool(), "SELECT 1")
    assert result == 1
    assert calls == 2


@pytest.mark.asyncio
async def test_fetchval_with_retry_raises_after_second_failure() -> None:
    """fetchval_with_retry stops after one retry and propagates the error."""
    calls = 0

    class BrokenPool:
        async def fetchval(self, query: str, *args):
            nonlocal calls
            calls += 1
            raise asyncpg.ConnectionDoesNotExistError("still closed")

    with pytest.raises(asyncpg.ConnectionDoesNotExistError):
        await fetchval_with_retry(BrokenPool(), "SELECT 1")
    assert calls == 2


@pytest.mark.asyncio
async def test_health_recovers_or_reports_when_startup_pool_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If startup DB pool fails, app boots and /health reports the DB error class name."""
    fake_redis = FakeRedis()

    async def failing_create_db_pool(url: str):
        raise ConnectionRefusedError("postgres not up")

    monkeypatch.setattr("shared.health.create_db_pool", failing_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)
    get_settings.cache_clear()

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 503
    assert resp.json() == {
        "status": "error",
        "service": "gateway",
        "postgres": "ConnectionRefusedError",
        "redis": "ok",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app", "expected_service"),
    [(gateway_app, "gateway"), (control_app, "control")],
)
async def test_health_ok_and_lifespan_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    app,
    expected_service: str,
) -> None:
    """GET /health runs SELECT 1 and PING and lifespan closes Postgres and Redis on shutdown."""
    fake_pool = FakePool()
    fake_redis = FakeRedis()

    async def fake_create_db_pool(url: str):
        return fake_pool

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)
    monkeypatch.setattr("gateway.main.run_migrations", _noop_migrations)
    get_settings.cache_clear()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "service": expected_service,
        "postgres": "ok",
        "redis": "ok",
    }
    assert fake_pool.queries == ["SELECT 1"]
    assert fake_redis.pinged is True
    assert fake_pool.closed is True
    assert fake_redis.closed is True


@pytest.mark.asyncio
async def test_health_reports_dependency_error_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /health returns 503 and the exception class name when Postgres or Redis fails."""
    fake_pool = FakePool(fail_with=ConnectionRefusedError("db down"))
    fake_redis = FakeRedis(fail_with=TimeoutError("redis timeout"))

    async def fake_create_db_pool(url: str):
        return fake_pool

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)
    monkeypatch.setattr("gateway.main.run_migrations", _noop_migrations)
    get_settings.cache_clear()

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 503
    assert resp.json() == {
        "status": "error",
        "service": "gateway",
        "postgres": "ConnectionRefusedError",
        "redis": "TimeoutError",
    }


@pytest.mark.asyncio
async def test_control_root_renders_jinja_html(monkeypatch: pytest.MonkeyPatch) -> None:
    """GET / on control service returns rendered Jinja2 HTML."""
    fake_pool = FakePool()
    fake_redis = FakeRedis()

    async def fake_create_db_pool(url: str):
        return fake_pool

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)
    monkeypatch.setattr("gateway.main.run_migrations", _noop_migrations)
    get_settings.cache_clear()

    async with control_app.router.lifespan_context(control_app):
        transport = httpx.ASGITransport(app=control_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Tomato AI Platform" in resp.text
    assert "control" in resp.text


@pytest.mark.asyncio
async def test_worker_logs_heartbeat(caplog: pytest.LogCaptureFixture) -> None:
    """worker.main emits 'worker alive' and stops cleanly when stop_event is triggered."""
    stop_event = asyncio.Event()

    async def stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop_event.set()

    with caplog.at_level(logging.INFO, logger="tomato.worker"):
        await asyncio.gather(
            run_worker(interval_seconds=60.0, stop_event=stop_event),
            stop_soon(),
        )

    assert any("worker alive" in rec.message for rec in caplog.records)


def test_create_redis_client_from_url() -> None:
    """create_redis_client creates an async Redis client from REDIS_URL."""
    client = create_redis_client("redis://localhost:6379/0")
    assert client.connection_pool.connection_kwargs["host"] == "localhost"
    assert client.connection_pool.connection_kwargs["port"] == 6379


def test_sanitize_database_url_strips_channel_binding() -> None:
    """Neon's channel_binding param is stripped while sslmode is preserved for asyncpg."""
    dsn = "postgresql://user:pass@ep-demo.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    assert sanitize_database_url(dsn) == (
        "postgresql://user:pass@ep-demo.aws.neon.tech/neondb?sslmode=require"
    )
    local = "postgresql://postgres:postgres@localhost:5432/tomato"
    assert sanitize_database_url(local) == local


@pytest.mark.asyncio
async def test_health_logs_root_cause_without_changing_json(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nested connection causes are logged for diagnostics while JSON keeps the top error name."""
    wrapped_err = ConnectionError("redis failed")
    wrapped_err.__cause__ = ConnectionRefusedError("refused")

    fake_pool = FakePool()
    fake_redis = FakeRedis(fail_with=wrapped_err)

    async def fake_create_db_pool(url: str):
        return fake_pool

    monkeypatch.setattr("shared.health.create_db_pool", fake_create_db_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: fake_redis)
    monkeypatch.setattr("gateway.main.run_migrations", _noop_migrations)
    get_settings.cache_clear()

    with caplog.at_level(logging.WARNING, logger="shared.health"):
        async with gateway_app.router.lifespan_context(gateway_app):
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.get("/health")

    assert resp.status_code == 503
    assert resp.json()["redis"] == "ConnectionError"
    assert any("ConnectionError(ConnectionRefusedError)" in rec.message for rec in caplog.records)
