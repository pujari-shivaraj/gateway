"""Unit tests for Step 16: Gateway GET / developer portal, off-hot-path Control proxy, and root ARCHITECTURE.md."""

from pathlib import Path

import httpx
import pytest
import respx

from gateway.main import app as gateway_app
from gateway.portal import PROXY_TIMEOUT, resolve_control_url
from shared.config import get_settings


class _FakePortalPool:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok

    async def fetchval(self, sql: str, *args):
        if not self.ok:
            raise ConnectionRefusedError("db offline")
        return 1

    async def close(self) -> None:
        return None


class _FakePortalRedis:
    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


async def _noop_migrations(pool) -> list[str]:
    return []


def _patch_gateway(monkeypatch: pytest.MonkeyPatch, *, eval_hooks: bool = True, control_url: str = "http://control.test"):
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true" if eval_hooks else "false")
    monkeypatch.setenv("CONTROL_URL", control_url)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or_test")
    get_settings.cache_clear()

    async def _fake_pool(dsn: str):
        return _FakePortalPool()

    monkeypatch.setattr("shared.health.create_db_pool", _fake_pool)
    monkeypatch.setattr("shared.health.create_redis_client", lambda url: _FakePortalRedis())
    monkeypatch.setattr("gateway.main.run_migrations", _noop_migrations)


@pytest.mark.asyncio
async def test_gateway_root_portal_renders_html_and_json_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET / serves a browser developer portal HTML page and JSON overview when Accept is JSON."""
    _patch_gateway(monkeypatch, eval_hooks=True)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_html = await client.get("/", headers={"Accept": "text/html"})
            assert r_html.status_code == 200
            assert "text/html" in r_html.headers["content-type"]
            assert "Tomato AI Platform" in r_html.text
            assert "POST /v1/chat/completions" in r_html.text
            assert "Create Temp Eval Key" in r_html.text
            assert 'href="#main-content"' in r_html.text
            assert 'role="tab"' in r_html.text
            assert r_html.text.count('class="demo-card') == 4
            assert "groq" in r_html.text
            assert "gemini" in r_html.text
            assert "openrouter" in r_html.text

            r_json = await client.get("/", headers={"Accept": "application/json"})
            assert r_json.status_code == 200
            body = r_json.json()
            assert body["service"] == "gateway"
            assert body["status"] == "ok"
            assert body["endpoints"]["agent"] == "http://test/agent"

            r_admin = await client.get("/admin", follow_redirects=False)
            assert r_admin.status_code == 303
            assert r_admin.headers["location"] == "/dashboard"


@pytest.mark.asyncio
async def test_gateway_root_hides_eval_mint_button_when_hooks_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temp eval key button is omitted on GET / when EVAL_HOOKS_ENABLED=false."""
    _patch_gateway(monkeypatch, eval_hooks=False)

    async with gateway_app.router.lifespan_context(gateway_app):
        transport = httpx.ASGITransport(app=gateway_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_html = await client.get("/", headers={"Accept": "text/html"})
            assert r_html.status_code == 200
            assert "pg-eval-btn" not in r_html.text
            assert "Create Temp Eval Key" not in r_html.text


@pytest.mark.asyncio
async def test_gateway_off_hot_path_proxies_control_routes_and_cookies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway proxies /agent, /login, /dashboard, /mcp cleanly to CONTROL_URL with cookies & redirects."""
    _patch_gateway(monkeypatch, control_url="http://control.internal")

    async with gateway_app.router.lifespan_context(gateway_app):
        with respx.mock(assert_all_called=False) as mock_http:
            mock_http.get("http://control.internal/agent?foo=bar").mock(
                return_value=httpx.Response(
                    200,
                    html="<h1>Refund Agent Proxy OK</h1>",
                    headers=[
                        ("set-cookie", "tomato_browser_id=abc; Path=/; HttpOnly"),
                        ("set-cookie", "tomato_agent_session=sess1; Path=/; HttpOnly"),
                    ],
                )
            )
            mock_http.post("http://control.internal/login").mock(
                return_value=httpx.Response(
                    303,
                    headers={
                        "Location": "http://control.internal/dashboard",
                        "Set-Cookie": "tomato_admin_session=tok1; Path=/; HttpOnly",
                    },
                )
            )
            mock_http.post("http://control.internal/mcp").mock(
                return_value=httpx.Response(
                    200,
                    text="data: {\"jsonrpc\":\"2.0\"}\n\n",
                    headers={"Content-Type": "text/event-stream"},
                )
            )

            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_agent = await client.get("/agent?foo=bar")
                assert r_agent.status_code == 200
                assert "Refund Agent Proxy OK" in r_agent.text
                set_cookies = r_agent.headers.get_list("set-cookie")
                assert len(set_cookies) == 2

                r_login = await client.post("/login", data={"token": "secret"}, follow_redirects=False)
                assert r_login.status_code == 303
                assert r_login.headers["location"] == "/dashboard"

                r_mcp = await client.post(
                    "/mcp",
                    headers={"Authorization": "Bearer admin-tok"},
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
                )
                assert r_mcp.status_code == 200
                assert "jsonrpc" in r_mcp.text

                # Gateway's own /api/eval/providers is never intercepted by Control proxy
                r_eval = await client.get("/api/eval/providers")
                assert r_eval.status_code == 200
                assert r_eval.json()["providers"] == ["groq", "gemini", "openrouter"]


@pytest.mark.asyncio
async def test_gateway_proxy_returns_502_when_control_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When CONTROL_URL is unreachable, proxied Control routes fail cleanly with 502."""
    _patch_gateway(monkeypatch, control_url="http://control.down")

    async with gateway_app.router.lifespan_context(gateway_app):
        with respx.mock(assert_all_called=False) as mock_http:
            mock_http.get("http://control.down/dashboard").mock(
                side_effect=httpx.ConnectError("connection refused")
            )
            assert PROXY_TIMEOUT.read == 70.0
            transport = httpx.ASGITransport(app=gateway_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r = await client.get("/dashboard")
                assert r.status_code == 502
                assert r.json()["error"]["code"] == "control_unreachable"
                recorded_req = mock_http.calls[0].request
                assert recorded_req.extensions.get("timeout", {}).get("read") == 70.0


def test_resolve_control_url_onrender_fallback_and_root_architecture_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Render gateway requests auto-resolve tomato-control if CONTROL_URL is still localhost, and root ARCHITECTURE.md exists."""
    monkeypatch.setenv("CONTROL_URL", "http://localhost:8001")
    get_settings.cache_clear()
    settings = get_settings()

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"host", b"gateway-b09z.onrender.com")],
        "scheme": "https",
        "server": ("gateway-b09z.onrender.com", 443),
    }
    from starlette.requests import Request

    req = Request(scope)
    assert resolve_control_url(req, settings) == "https://tomato-control.onrender.com"

    root_dir = Path(__file__).resolve().parent.parent
    assert (root_dir / "README.md").is_file()
    assert (root_dir / "ARCHITECTURE.md").is_file()
    assert (root_dir / "docs" / "ARCHITECTURE.md").is_file()

    readme_txt = (root_dir / "README.md").read_text(encoding="utf-8")
    assert "## Test Logins & Demo Access" in readme_txt
    assert "## AI Usage Log" in readme_txt

    arch_txt = (root_dir / "ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "```mermaid" in arch_txt
    assert "## Data Model" in arch_txt
    assert "## Design Trade-Offs" in arch_txt
