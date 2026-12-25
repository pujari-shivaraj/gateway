# Tomato AI Platform

Internal OpenAI-compatible LLM gateway, async observability pipeline, control plane, prompt registry & evaluation engine, and reference refund-resolution agent built for Tomato's product teams.

Routes `/v1/chat/completions` traffic across **Groq**, **Google Gemini**, and **OpenRouter** behind unified API keys, with policy-based routing, circuit breakers, retries, per-key RPM and monthly INR/token budgets, PII redaction, blocked-topic guardrails, JSON-schema validation/repair, `pgvector` semantic caching, versioned prompts, offline evals, and Postgres-backed request traces.

---

## Live Links

| Service | Live URL | Key Endpoints |
| --- | --- | --- |
| **Gateway (Data Plane + Trace Worker)** | https://gateway-b09z.onrender.com | `GET /health`, `POST /v1/chat/completions`, `POST /api/eval/team`, `GET /api/eval/providers` |
| **Control Plane (UI, Evals, Admin, Agent)** | https://tomato-control.onrender.com | `GET /agent`, `GET /dashboard`, `GET /teams`, `GET /prompts`, `GET /evals`, `GET /health` |

*(Free Render services sleep after 15 minutes idle: `tomato-gateway` is kept warm via `cron-job.org` (`0,13,26,39,52 * * * *`, staying inside Render's `750 hrs/mo` cap and Neon's `100 CU-hrs/mo` auto-suspend), while `tomato-control` wakes transparently on demand via `gateway`'s `70 s` proxy timeout — every `/agent`, `/dashboard`, `/teams`, `/prompts`, `/evals`, and `/mcp` route also works directly under **`https://gateway-b09z.onrender.com`**.)*

---

## Architecture

```mermaid
flowchart LR
    Client["Product Teams / Eval Scripts"] -->|Bearer tmt_ key| GW["Gateway FastAPI (uvloop + httptools)"]
    Agent["Refund Agent /agent (AsyncOpenAI)"] -->|X-Tomato-Session + model auto| GW
    Evals["Eval Runner Loop (control/evals.py)"] -->|X-Tomato-Cache off| GW

    subgraph HotPath["Gateway Hot Path (until last byte / DONE)"]
        Auth["Auth: 30s RAM -> 5m Redis -> Postgres"] --> Limits["Limits: 1 Redis Pipeline (RPM + Monthly Budgets)"]
        Limits --> Guard["Prompts + PII Redact + Blocked Topics"]
        Guard --> Cache["pgvector Semantic Cache + Entity Guard"]
        Cache -->|Miss| Route["Policy Router + Circuit Breaker + Retries"]
        Route --> Providers["Groq / Gemini / OpenRouter / Mock"]
    end

    GW --> Auth
    Providers -->|After last byte / DONE| Bg["BackgroundTasks: 1 Redis Pipeline (Usage + XADD traces)"]
    Bg --> Stream["Redis Stream: traces (MAXLEN ~100k)"]
    Stream -->|XREADGROUP COUNT 100 BLOCK 30s| Worker["Worker Process (worker/main.py)"]
    Worker -->|executemany batch| PG[("Neon Postgres + pgvector")]
    Control["Control Plane (control/main.py)"] --> PG
    Control --> Redis[("Upstash Redis")]
```

---

## Request Hot-Path Flow

Every call to `POST /v1/chat/completions` executes these stages cleanly in order:

1. **Context initialization (`init_request_context`)**: Runs `async` (no threadpool hop) to assign `X-Tomato-Request-Id`, capture `X-Tomato-Session`, and start the request timer.
2. **Three-tier API-key auth (`gateway/auth.py`)**: Hashes `Authorization: Bearer <key>` with SHA-256 and checks **in-process RAM (`30 s`) -> Redis `auth:key:<hash>` (`5 min`) -> Postgres `teams JOIN api_keys`**. Invalid or revoked keys return `401 invalid_api_key`.
3. **RPM & budget limits (`gateway/limits.py`)**: Executes **one non-transactional Redis pipeline** (`INCR rpm`, `EXPIRE rpm 70`, `GET spend_inr`, `GET tokens`) and enforces per-key RPM (`429 rate_limit_exceeded` + `Retry-After`) and per-team monthly INR/token caps (`429 budget_exceeded`).
4. **Prompt resolution & rendering (`gateway/prompts.py`, `shared/templates.py`)**: Optional `"prompt": {"name", "variables", "version"}` is stripped from upstream payloads, fetched via a **10 s process-memory active cache**, safely regex-rendered (`400 missing_prompt_variable` on missing vars), and prepended as the system message.
5. **PII redaction (`shared/pii.py`)**: Redacts `EMAIL` -> `AADHAAR` (Verhoeff-validated) -> `PAN` -> Indian `PHONE` across message text, parts, and historical tool arguments before any data leaves the gateway (including embedding calls, logs, and traces).
6. **Blocked topics (`gateway/policy.py`)**: Checks redacted user text for whole-word topic matches and, if Gemini embeddings succeed (`800 ms` timeout, `500`-entry LRU cache), cosine similarity `>= 0.80` (`400 content_policy_violation`).
7. **Semantic cache lookup (`gateway/cache.py`)**: When eligible (no tools/tool history, `n=1`, `temperature <= 0.3`, no `X-Tomato-Cache: off`, no chaos, `cache_ttl_s > 0`), checks `pgvector` HNSW cosine similarity `>= team.cache_threshold` combined with exact `exact_hash` and `entities` match. Hits replay immediately at zero cost (`X-Tomato-Cache: hit`).
8. **Policy routing, circuit breaker & fallback (`gateway/router.py`, `shared/breaker.py`, `gateway/resilience.py`)**: Orders real providers by `cheapest`, `fastest` (in-memory EWMA TTFT synced to Redis every `10 s`), or `best_quality` (`mock` allowed only when `team.policy == 'mock'`). Skips `OPEN` circuit breakers and chaos-flagged providers, retries retryable errors once with exponential backoff + jitter (`200 ms`, `Retry-After` capped at `2 s`), falls back before the first SSE byte, and validates `response_format` (`json_schema` / `json_object`) with 1 repair retry (`422 schema_validation_failed`).

**Where the hot path ends:** The hot path ends as soon as the final byte (`data: [DONE]\n\n` for SSE streams or JSON response body) is sent to the client. All trace serialization (`XADD traces`), monthly usage deductions (`INCRBY` / `INCRBYFLOAT`), circuit-breaker state writes, EWMA Redis syncs, and cache entry inserts run afterward in FastAPI `BackgroundTasks` (never blocking or failing the response).

---

## Environment Variables

All environment variables are validated centrally in [shared/config.py](file:///g:/gateway/shared/config.py) and listed in [.env.example](file:///g:/gateway/.env.example):

| Variable | Default | Service(s) | Purpose |
| --- | --- | --- | --- |
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/tomato` | Gateway, Worker, Control, Scripts | Neon / Postgres connection DSN (SSL auto-enabled for non-local hosts) |
| `REDIS_URL` | `redis://localhost:6379/0` | Gateway, Worker, Control | Upstash `rediss://` or local Redis TCP URL |
| `GROQ_API_KEY` | `""` | Gateway | Groq OpenAI-compatible API key |
| `GEMINI_API_KEY` | `""` | Gateway | Google AI Studio Gemini key (chat + embeddings) |
| `OPENROUTER_API_KEY` | `""` | Gateway | OpenRouter API key |
| `GROQ_MODELS` | `openai/gpt-oss-120b,openai/gpt-oss-20b` | Gateway, Control | Comma-separated Groq model IDs in catalog |
| `GEMINI_MODELS` | `gemini-3.5-flash-lite,gemini-3.1-flash-lite` | Gateway, Control | Comma-separated Gemini chat model IDs in catalog |
| `OPENROUTER_MODELS` | `nvidia/nemotron-3.5-lightning:free,nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | Gateway, Control | Comma-separated OpenRouter model IDs in catalog |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Gateway | Gemini embedding model (`768` dimensions) for guardrails and cache |
| `USD_INR_RATE` | `85.0` | Gateway, Control | USD -> INR cost conversion multiplier |
| `EVAL_HOOKS_ENABLED` | `false` | Gateway | Enables `/api/eval/*` hooks and `X-Tomato-Chaos` header when `true` |
| `ADMIN_TOKEN` | `""` | Control, MCP | Admin login password and `Authorization: Bearer` token for control APIs & `/mcp` |
| `GATEWAY_URL` | `http://localhost:8000` | Control, Scripts | Base URL of gateway called by `/evals`, `/agent`, and `sdk_check.py` |
| `CONTROL_URL` | `http://localhost:8001` | Control, MCP | Base URL of control service called by `mcp_server` in `stdio` mode |
| `EVAL_RUNNER_KEY` | `""` | Control | Tomato `tmt_...` API key used by background eval runner loop |
| `AGENT_API_KEY` | `""` | Control | Tomato `tmt_...` API key used by `/agent` (`AsyncOpenAI`) |
| `MOCK_DELAY_MS` | `500` | Gateway | Deterministic delay (ms) for `MockProvider` |
| `PORT` | `8000` | Gateway, Control | HTTP server listen port (`8001` locally for control, `10000` on Render) |

---

## Automated Grader Contract & Test Hooks

When `EVAL_HOOKS_ENABLED=true` on the gateway:

- `POST /api/eval/team` (optional JSON `{"rpm", "budget_inr", "blocked_topics"}`) -> creates an `eval-<short>` team and returns `{"api_key": "tmt_..."}`.
- `GET /api/eval/providers` -> returns `{"providers": [...]}` listing configured real providers (`"groq"`, `"gemini"`, `"openrouter"` — never `"mock"`).
- `X-Tomato-Chaos: fail-provider=<name>` -> forces synthetic `503` on `<name>` for that single request (never poisons the shared circuit breaker); gateway succeeds via fallback.
- Unknown model names including `"model": "auto"` route via the team's policy (`cheapest`, `fastest`, `best_quality`).

When `EVAL_HOOKS_ENABLED=false`, both `/api/eval/*` endpoints return `404` and chaos headers are ignored.

---

## Test Logins & Demo Access

| Surface | URL (Unified Host) | Access / Credentials |
| --- | --- | --- |
| **Gateway Portal & API Tester** | https://gateway-b09z.onrender.com/ | **Public (no login).** Paste a `tmt_` key or click **Create Temp Eval Key** (when `EVAL_HOOKS_ENABLED=true`). |
| **Refund Resolution Agent** | https://gateway-b09z.onrender.com/agent | **Public (no login).** Try pre-filled scenarios like *"Order 1007 (50m late)"* to see gateway traces. |
| **Admin UI (`/dashboard`, `/teams`, `/prompts`, `/evals`)** | https://gateway-b09z.onrender.com/login | Requires **`ADMIN_TOKEN`** (set via env var; [.env.example](file:///g:/gateway/.env.example) uses local placeholder `change-me` — no real secrets are committed). |
| **Control JSON APIs & `/mcp`** | https://gateway-b09z.onrender.com/mcp | Send `Authorization: Bearer <ADMIN_TOKEN>`. |
| **Gateway API (`POST /v1/chat/completions`)** | https://gateway-b09z.onrender.com/v1/chat/completions | Provision a temporary `tmt_...` API key via `POST /api/eval/team`. |

---

## Running Locally

1. **Copy environment template and fill keys:**
   ```powershell
   copy .env.example .env
   ```
2. **Start Postgres (`pgvector`), Redis, Gateway (`:8000`), Worker, and Control (`:8001`):**
   ```powershell
   docker compose up --build -d
   ```
3. **Seed initial prompts, 12-case eval dataset, and 30 mock orders (`1001`–`1030`), then provision runner & agent keys:**
   ```powershell
   docker compose exec gateway python scripts/seed.py
   docker compose exec gateway python scripts/create_team.py eval-runner --rpm 60
   docker compose exec gateway python scripts/create_team.py refund-agent-team --policy best_quality --rpm 60
   ```
   Put those two printed keys into `.env` (`EVAL_RUNNER_KEY=...`, `AGENT_API_KEY=...`) and run `docker compose up -d control`.
4. **Verify locally:**
   ```powershell
   pytest -q -m "not integration"
   bash scripts/smoke.sh http://localhost:8000 http://localhost:8001
   ```
   Open `http://localhost:8001/dashboard`, `http://localhost:8001/teams`, `http://localhost:8001/prompts`, `http://localhost:8001/evals`, and `http://localhost:8001/agent`.

---

## Deploying to Render

Deployment is defined cleanly in [render.yaml](file:///g:/gateway/render.yaml) (`tomato-gateway` via `Dockerfile.gateway`, `tomato-control` via `Dockerfile.control`, region `singapore`, plan `free`).

1. Provision Neon Postgres (`pgvector` enabled) and Upstash Redis (`rediss://`).
2. Deploy via Render Blueprint (`render.yaml`) and set `sync: false` secrets on both services (`DATABASE_URL`, `REDIS_URL`, provider keys, `ADMIN_TOKEN`, `EVAL_RUNNER_KEY`, `AGENT_API_KEY`), ensuring `GATEWAY_URL` on `tomato-control` points to the live gateway URL.
3. Run `python scripts/seed.py` once against Neon, add `/health` on `tomato-gateway` to `cron-job.org` (`0,13,26,39,52 * * * *`), and verify with `bash scripts/smoke.sh <GATEWAY_URL> <CONTROL_URL>`. See [docs/DEPLOY.md](file:///g:/gateway/docs/DEPLOY.md) for the full step-by-step guide.

---

## MCP Server (Bonus): Observability from Claude Desktop & Claude Code

[mcp_server/server.py](file:///g:/gateway/mcp_server/server.py) implements a read-only **FastMCP** server over the Control API (`ADMIN_TOKEN`-authenticated; it never connects to Postgres or Redis directly) and resolves relative dates like `"yesterday"` and `"today"` in **`Asia/Kolkata`** time.

### Available Read-Only Tools

| Tool | Description | Control Endpoint Called |
| --- | --- | --- |
| `spend_by_team(date_from, date_to)` | Spend (INR), token totals, and request counts per team | `GET /api/spend?from=&to=` |
| `top_spender(date="yesterday")` | Highest-spending team on a given IST date (`yesterday` / `today` / `YYYY-MM-DD`) | `GET /api/spend?from=&to=` |
| `team_usage(team_name)` | Team monthly budget vs spend %, RPM limit, policy, active keys, and 24h cache hit rate | `GET /api/teams`, `GET /api/metrics` |
| `error_rate(window="24h")` | Error rate %, error count, fallback count, and latency percentiles | `GET /api/metrics?window=` |
| `provider_health(window="24h")` | Per-provider Redis circuit-breaker state (`CLOSED`/`OPEN`/`HALF_OPEN`) and fallback counts | `GET /api/providers/health` |
| `recent_traces(team_name="", limit=20)` | Latest redacted request traces (`[PHONE]`, `[EMAIL]`, etc.), filtered by team | `GET /api/traces` |

### Option 1 — Connect to the Live Streamable HTTP `/mcp` Endpoint (Claude Code)

Add the deployed `/mcp` endpoint with your `ADMIN_TOKEN` Bearer header:

```bash
claude mcp add --transport http tomato-ai https://tomato-control.onrender.com/mcp \
  --header "Authorization: Bearer <YOUR_ADMIN_TOKEN>"
```

### Option 2 — Connect Locally over `stdio` (Claude Desktop / Claude Code)

Add this block to your Claude Desktop config (`%APPDATA%\Claude\claude_desktop_config.json` on Windows, or `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS), pointing `CONTROL_URL` at either `http://localhost:8001` or `https://tomato-control.onrender.com`:

```json
{
  "mcpServers": {
    "tomato-ai": {
      "command": "G:/gateway/.venv/Scripts/python.exe",
      "args": ["-m", "mcp_server.server"],
      "cwd": "G:/gateway",
      "env": {
        "CONTROL_URL": "https://tomato-control.onrender.com",
        "ADMIN_TOKEN": "<YOUR_ADMIN_TOKEN>"
      }
    }
  }
}
```

### Example Question & Answer

- **User asks:** *"Which team spent the most yesterday?"*
- **Assistant calls:** `top_spender(date="yesterday")` → resolves yesterday in `Asia/Kolkata` and calls `GET /api/spend?from=<YYYY-MM-DD>&to=<YYYY-MM-DD>` with `Authorization: Bearer <ADMIN_TOKEN>`.
- **Example reply:** *"refund-agent-team spent the most yesterday (`2026-12-23`, `Asia/Kolkata`): ₹42.125 across 20,000 tokens and 35 requests."*

---

## Load Test Results (G2)

Script: [loadtest/stream.js](file:///g:/gateway/loadtest/stream.js) (`stream: true`, `X-Tomato-Cache: off`, `policy='mock'`, `MOCK_DELAY_MS=500`, checking HTTP `200` and `data: [DONE]`).  
Report generator: [scripts/overhead_report.py](file:///g:/gateway/scripts/overhead_report.py) querying `overhead_ms = latency_ms - provider_ms` from Postgres `traces`.

**Test machine:** Windows 11 AMD64 (`10.0.26300`), `8` logical CPUs, `7.8 GB` RAM, Docker Desktop (`pgvector:pg16`, `redis:7`, `gateway` single `uvicorn` worker), `k6 v2.4.0`.

### Local Docker Compose (`50` virtual users, `2 minutes` — Before vs After)

| Run | Requests | Throughput | Error Rate | Overhead p50 | Overhead p95 | TTFT p50 | Total p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (Before)** | 9,152 | 75.88 req/s | 0.00% | 39.32 ms | **99.59 ms** | 561.80 ms | 662.89 ms |
| **Optimized (After)** | 10,565 | 87.66 req/s | 0.00% | **10.81 ms** | **44.24 ms** | 527.24 ms | 620.05 ms |

**What caused `99.59 ms` baseline overhead and how we cut p95 by 55.6% (to `44.24 ms`):**
1. **`async def init_request_context` (`gateway/chat.py`)**: FastAPI previously ran the synchronous `def` dependency in AnyIO's 40-thread pool, causing 18–26 ms queuing right after `ctx.started_at` under 50 VUs. Making it `async def` eliminated threadpool hopping completely.
2. **Fused single Redis pipeline (`gateway/limits.py`, `gateway/traces.py`)**: Combined sequential `check_rpm` + `check_budget` into **one non-transactional pipeline** (`INCR`, `EXPIRE`, `GET spend`, `GET tokens`) and batched background `charge_usage` + `XADD traces` into one pipeline.
3. **`uvloop` + `httptools` + `--no-access-log` (`requirements.txt`, `start-gateway.sh`)**: Switched `uvicorn` from pure-Python `asyncio` + `h11` + synchronous per-request stdout access logging to Cython `uvloop` and C `httptools`.
4. **In-memory catalog cache & PII fast path (`shared/catalog.py`, `shared/pii.py`)**: Cached parsed catalog entries via `@lru_cache` and avoided full `deepcopy` on plain-text messages.

### Light Live Render Run (`10` virtual users, `1 minute`)

| Run | Requests | Throughput | Error Rate | Overhead p50 | Overhead p95 | TTFT p50 | Total p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Render Free (`0.1 CPU`, `10 VUs`, `1m`)** | 583 | 9.61 req/s | 0.00% | 198.44 ms | 229.19 ms | 698.55 ms | 730.39 ms |

> [!NOTE]
> Render's free tier allocates **`0.1` shared vCPU** per web service and shares CPU with `worker/main.py` while talking to Upstash Redis (`check_limits` RTT), so live free-tier gateway overhead is **`229.19 ms` p95** (`1,166 / 1,166` k6 checks passed, `0.00%` errors) and is not expected to meet `< 50 ms` (local multi-core laptop numbers above verify `< 50 ms` gateway code overhead). Comparing against the pre-optimization live baseline (`491` reqs, `398.18 ms` p50 / `442.77 ms` p95), Step 14 cut live Render gateway overhead nearly in half (`-48%` p95).

```powershell
# Reproduce locally (after starting docker compose and creating a mock-policy team key):
k6 run -e GATEWAY_URL=http://localhost:8000 -e TOMATO_API_KEY=<tmt_key> -e VUS=50 -e DURATION=2m loadtest/stream.js
docker compose exec -T gateway python scripts/overhead_report.py --team <team_name> --minutes 15
```

---

## Design Decisions

- **Circuit breaker constants (`shared/config.py`, `shared/breaker.py`)**: `5` failures inside a `30 s` Redis ZSET sliding window trip `OPEN` for `30 s`; `HALF_OPEN` uses a single `SET NX` probe lock (`open_seconds` TTL). Breaker reads are cached in memory for `2 s` so normal requests hit 0 Redis calls; `X-Tomato-Chaos` raises synthetic `503` without poisoning the shared breaker.
- **Semantic cache safety (`gateway/cache.py`)**: Strictly isolated per `team_id`; requires matching canonical `exact_hash` (model, temperature, top_p, max_tokens, response_format, prompt name/version, and prior turns), cosine similarity `>= team.cache_threshold`, unexpired `cache_ttl_s`, and **identical sorted `entities`** (`\b[A-Za-z_]*\d[\w-]*\b`) so `"refund order 1042"` never serves `"refund order 1043"`. Disabled automatically on tool calls, `temperature > 0.3`, `n != 1`, `X-Tomato-Cache: off`, or chaos; embedding timeouts (`800 ms`) degrade to cache miss.
- **Pre-call budget overshoot (`gateway/limits.py`)**: Checking `spend_inr` / `tokens` before the provider call (and charging actual provider usage after `[DONE]`) allows concurrent in-flight requests starting below the cap to overshoot slightly, rather than blocking valid requests upfront by over-reserving `max_tokens`.
- **Three-tier auth & 10 s prompt cache (`gateway/auth.py`, `gateway/prompts.py`)**: Auth caches keys in RAM (`30 s`) and Redis (`5 min`) to keep Upstash under 500K commands/mo. Admin `/teams` updates and key revocations immediately delete Redis `auth:key:<hash>` keys, propagating across gateway instances within **30 s**. Active prompt promotions cache for `10 s` and go live with no redeploy.

---

## Known Limitations & What Breaks First at 10x Traffic

### Known limitations & graded feature coverage
- **Graded coverage**: Automated unit tests cover **M1** (`test_providers_and_chat.py`, `test_auth_and_hooks.py`), **M2** (`test_routing_and_resilience.py`), **M3** (`test_limits_and_budgets.py`), **M4** (`test_semantic_cache.py`), **M5** (`test_guardrails.py`), **M6** (`test_prompts.py`, `test_evals.py`), **M7** (`test_traces_worker_dashboard.py`), **M8** (`test_agent.py`), **G1** (`test_teams_admin.py`), **G2/Engineering** (`test_loadtest_and_ci.py`, CI + k6), and **Bonus MCP Server** (`test_mcp_server.py`).
- **Explicit gaps**: **G3 (Shadow traffic)** and remaining bonus items (**A/B online metrics routing**, **Hindi PII detection**) are **not implemented** and have no code or tests.
- **Single-worker memory state**: Agent conversation state (`OrderedDict` max `500` sessions) and auth/prompt RAM caches assume single-worker free tier; multi-replica scale-out shares Postgres/Redis state cleanly (within the 30 s auth TTL) except `/agent` session memory would move to Redis.
- **Buffered schema streaming**: Streaming requests with `response_format` (`json_schema`/`json_object`) buffer upstream SSE internally to validate and allow 1 repair retry before streaming chunks to the client.
- **Integration test separation**: `test_integration_worker_and_dashboard_queries_against_postgres` is marked `integration` and skipped in CI (`pytest -q -m "not integration"`) because CI runs without Docker Compose Postgres.

### What breaks first at 10x traffic (~750–900 req/s, 500 concurrent streams)
1. **First — Upstash Redis free-tier quota (`500K` commands/month)**: At 10x load (`~800 req/s`), 1 pre-call pipeline (`4` cmds) + 1 background pipeline (`~3–5` cmds) = `~6,400` Redis commands/sec, exhausting the monthly 500K quota in under **90 seconds**.
2. **Second — Single `0.1 CPU` / `512 MB` container**: A single `uvicorn` worker saturates 0.1 CPU around ~10 req/s and risks OOM under 500 concurrent buffered/tool streams plus `worker/main.py` sharing the container.
3. **Third — Worker drain rate & `worker` -> Postgres**: A single `XREADGROUP COUNT 100` consumer writing 100-row Postgres batches over Neon's `max_size=5` pool would fall behind at 800 req/s, backing up `traces` stream until `MAXLEN ~ 100000` starts evicting oldest traces.
4. **Fourth — Upstream provider free RPM & Gemini Embeddings**: Real upstream keys hit `429` quickly under 10x traffic, tripping circuit breakers and falling back to error or cache-miss paths.

---

## AI Usage Log

Built interactively across 16 incremental steps using an AI coding assistant (**Antigravity / Gemini**):

| Area | How AI Assisted | Human Verification & Ownership |
| --- | --- | --- |
| **Architecture, Infra & Schema** | Drafted [migrations/](file:///g:/gateway/migrations/002_teams.sql), Render/Docker manifests, Neon/Upstash TLS pooling, and module separation. | Provisioned Neon, Upstash, and Render accounts; configured provider API keys and secrets; ran `smoke.sh` live. |
| **Hot Path & Resilience** | Implemented OpenAI-compatible adapters, policy routing, Redis circuit breaker, RPM/INR budgets, PII Verhoeff/regex guardrails, JSON repair, and `pgvector` semantic cache. | Queried live provider catalogs to pick free tool-capable models and reviewed hot-path boundaries line by line. |
| **Load Testing & Profiling** | Authored [loadtest/stream.js](file:///g:/gateway/loadtest/stream.js), [overhead_report.py](file:///g:/gateway/scripts/overhead_report.py), and hot-path optimizations (`async def init_request_context`, single Redis pipelines, `uvloop` + `httptools`). | Installed k6, executed local 50-VU and live Render 10-VU load tests, and verified before (`99.59 ms`) vs after (`44.24 ms`) traces. |
| **Control UI, Agent & MCP** | Generated Jinja2/HTMX/Chart.js templates, Gateway Developer Portal (`gateway/portal.py`), refund agent loop, and read-only FastMCP server. | Tested live `/agent`, `/evals`, `/teams`, `/mcp` against deployed URLs and audited git history + docs for submission. |
