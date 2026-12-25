# Tomato AI Platform — Architecture Overview

*(Detailed incremental build notes also live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).)*

## System Architecture

Tomato separates the **latency-sensitive Gateway data plane** from the **Control Plane, async Trace Worker, Eval Runner, MCP Server, and Refund Agent** while exposing every endpoint behind one public hostname (`gateway`) plus a direct Control URL:

```mermaid
flowchart LR
    Client["Product Teams / SDK / Browser"] -->|POST /v1/chat/completions| GW["Gateway (FastAPI + uvloop + httptools)"]
    Client -->|GET / or /agent /dashboard /mcp| Portal["Gateway Portal & Off-Hot-Path Proxy (gateway/portal.py)"]

    subgraph HotPath["Gateway Hot Path (ends when last byte / DONE is sent)"]
        Auth["3-Tier Auth: 30s RAM -> 5m Redis -> Postgres"] --> Limits["1 Redis Pipeline: RPM + Monthly Budgets"]
        Limits --> Guard["Prompts (10s cache) -> PII Redact -> Blocked Topics"]
        Guard --> Cache["pgvector Semantic Cache + Entity Guard"]
        Cache -->|Miss| Route["Policy Router + Redis Circuit Breaker + Retry"]
        Route --> LLMs["Groq / Gemini / OpenRouter / Mock"]
    end

    GW --> Auth
    LLMs -->|After response / DONE| Bg["BackgroundTasks: 1 Redis Pipeline (Usage + XADD traces)"]
    Bg --> Stream["Upstash Redis Stream: traces (MAXLEN ~100k)"]
    Stream -->|XREADGROUP COUNT 100 BLOCK 30s| Worker["Trace Worker (worker/main.py)"]
    Worker -->|asyncpg executemany| PG[("Neon Postgres + pgvector")]

    Portal --> Control["Control Plane (control/main.py): Dashboard, Teams, Prompts, Evals, /agent, /mcp"]
    Control --> PG
    Control --> Redis[("Upstash Redis")]
```

---

## Core Architectural Boundaries

1. **Where the hot path ends (`gateway/chat.py`):**
   - Only operations required to validate, protect, cache-check, route, and stream bytes to the caller run inside `/v1/chat/completions`.
   - As soon as the final JSON byte or `data: [DONE]\n\n` chunk flushes, the hot path ends (`latency_ms` stops, `overhead_ms = latency_ms - provider_ms` is recorded).
   - Trace emission (`XADD traces`), monthly usage deductions (`INCRBY` / `INCRBYFLOAT`), EWMA TTFT syncs, circuit-breaker writes, and semantic cache inserts run asynchronously afterward in FastAPI `BackgroundTasks` and never fail the client response.
2. **Distributed resilience (`shared/breaker.py`, `gateway/resilience.py`):**
   - Per-provider Redis ZSET circuit breakers open after `5` failures inside `30 s`, stay `OPEN` for `30 s` (reads cached in RAM for `2 s`), and transition to `HALF_OPEN` with a single `SET NX` probe lock.
   - `X-Tomato-Chaos: fail-provider=<name>` simulates `503` for a single request without recording into the shared breaker.
   - Streaming fallback occurs only before the first chunk reaches the client.
3. **Cache isolation & entity safety (`gateway/cache.py`):**
   - Cached responses are partitioned by `team_id`, canonical parameter/context `exact_hash`, cosine similarity `>= team.cache_threshold` (`pgvector` HNSW), `expires_at > now()`, and **identical extracted numeric/ID `entities`** so `"order 1042"` never serves `"order 1043"`.
4. **Security & observability (`shared/pii.py`, `shared/keys.py`, `mcp_server/server.py`):**
   - API keys (`tmt_<random>`) are stored strictly as SHA-256 hashes; logs store `key_id`/`key_prefix`, never raw keys.
   - PII (`EMAIL`, Verhoeff-validated `AADHAAR`, `PAN`, Indian `PHONE`) is scrubbed before leaving the gateway (including before embeddings, logs, and Postgres trace previews).
   - Read-only `FastMCP` tools (`/mcp` HTTP & local `stdio`) authenticate with Bearer `ADMIN_TOKEN` and call Control HTTP endpoints rather than touching Postgres or Redis directly.

---

## Data Model

### Postgres Tables (`migrations/001`–`008` + `schema_migrations`)

| Table | Purpose & Key Columns |
| --- | --- |
| `schema_migrations` | Applied migration filenames (`version` PK, `applied_at`), guarded by `pg_advisory_xact_lock`. |
| `teams` | Per-team routing `policy` (`cheapest \| fastest \| best_quality \| mock`), `rpm`, `budget_inr`, `budget_tokens`, `blocked_topics` (`TEXT[]`), `cache_threshold`, `cache_ttl_s`. |
| `api_keys` | Hashed keys (`team_id` FK, `key_prefix` 8-char display prefix, unique SHA-256 `key_hash`, `revoked`). Raw keys are never stored. |
| `traces` | Async request telemetry (`request_id` PK, `ts`, `team_id`, `key_id`, `session_id`, `policy`, `provider`, `model_requested`/`model_used`, `status_code`, `error_code`, `stream`, `tokens_in`/`tokens_out`, `usage_estimated`, `cost_inr`, `latency_ms`, `ttft_ms`, `provider_ms`, `overhead_ms`, `cache_hit`, `fallbacks`, `chaos`, `redactions` JSONB, `schema_repaired`, `prompt_name`/`prompt_version`, redacted `prompt_preview`/`response_preview`). Indexed on `(ts DESC)` and `(team_id, ts DESC)`. |
| `cache_entries` | Semantic cache (`team_id` FK, `exact_hash`, `embedding vector(768)` w/ HNSW `vector_cosine_ops` index, `entities TEXT[]`, `response` JSONB, `expires_at`, `hits`). |
| `prompts`, `prompt_versions`, `active_versions` | Versioned prompt registry (`name`, `version`, `system_template`, `variables TEXT[]`, zero-deploy `active_versions` pointer). |
| `eval_datasets`, `eval_cases`, `eval_runs`, `eval_results` | Prompt eval suite (`scorer` `exact \| contains \| json_field`, queued/running jobs claimed via `FOR UPDATE SKIP LOCKED`, per case × version × model score/latency/INR cost). |
| `orders`, `tickets` | Refund agent mock domain (`30` orders `delivered \| late \| damaged \| cancelled`, `promised_at`, `delivered_at`, `refunded`, `refund_inr`) and escalation tickets. |

### Redis Keys & Streams (Upstash `rediss://`)

| Key / Stream | TTL / Shape | Purpose |
| --- | --- | --- |
| `auth:key:{sha256}` | `300 s` | Tier-2 cached serialized `Team` (`id` + limits + policy); invalidated on `/teams` edits & key revocation. |
| `rpm:{key_id}:{epoch_min}` | `70 s` | Per-key requests-per-minute sliding bucket (`INCR` + `EXPIRE`). |
| `spend_inr:{team_id}:{yyyymm}` & `tokens:{team_id}:{yyyymm}` | Monthly (`~35 d`) | Atomic monthly INR float & token counters (`INCRBYFLOAT` / `INCRBY` off hot path). |
| `breaker:{provider}:state`, `:failures`, `:probe` | Dynamic | Per-provider distributed circuit breaker (`OPEN` state JSON, failure ZSET timestamps, `SET NX` probe lock). |
| `routing:ttft_ewma_ms` | Persistent hash | Cross-worker rolling EWMA TTFT latencies synced every `10 s`. |
| `traces` (Redis Stream) | `MAXLEN ~ 100000` | Async trace queue consumed by worker group `trace-writers` (`XREADGROUP COUNT 100 BLOCK 30000`). |

---

## Design Trade-Offs

| Decision | Trade-Off Made | Why Chosen for Tomato |
| --- | --- | --- |
| **Pre-call budget check vs reservation** (`gateway/limits.py`) | Concurrent in-flight streams starting below the INR/token limit can slightly overshoot the monthly cap before finishing. | Avoids blocking valid streaming calls by over-reserving worst-case `max_tokens` upfront and keeps hot-path Redis to one `GET`+`INCR` pipeline. |
| **Buffered schema streaming** (`gateway/chat.py`, `gateway/schema.py`) | Streaming calls with `response_format` (`json_schema` / `json_object`) buffer upstream tokens internally before sending SSE chunks, raising TTFT. | You cannot validate full JSON compliance or trigger a single automatic repair retry after partial malformed tokens have already streamed to the caller. |
| **30 s RAM + 5 min Redis auth cache** (`gateway/auth.py`) | Revoking a key or updating team budgets takes up to `30 s` to propagate to all gateway RAM caches (Redis cache clears immediately). | Eliminates repeated Postgres/Redis lookups on every request, keeping local overhead `< 45 ms` p95 and Upstash under `500K` commands/month. |
| **`XREADGROUP BLOCK 30000`** (`worker/main.py`) | Long idle blocks delay worker shutdown slightly unless cancelled, vs rapid `1 s` polling. | Limits idle Redis reads to ~2 commands/min (~86K/month), protecting Upstash's `500K` free-tier command quota. |
| **Unified off-hot-path proxy** (`gateway/portal.py`) | Gateway proxies `/agent`, `/dashboard`, `/teams`, `/prompts`, `/evals`, and `/mcp` to `control` instead of keeping two unlinked hostnames; uses a `70 s` read timeout so sleeping `control` wakes cleanly on demand. | Satisfies single-hostname testing while keeping `/v1/chat/completions` (`0.0 ms` hot-path impact) warm `<= 744 hrs/mo` (`< 750` Render cap). |
| **Event-driven eval wakeup** (`control/evals.py`, `control/main.py`) | Uses `eval_wake_event` on `/evals/runs` submit with a `1800 s` fallback instead of `5 s` idle DB polling; externally inserted `eval_runs` rows wait for fallback or next submit. | Stops `17,280` idle Neon queries/day so Neon hits its `5`-minute auto-suspend and stays within `100 CU-hours/month`. |
| **Stateless Streamable HTTP `/mcp`** (`mcp_server/server.py`) | Disables long-lived server-push notification streams in favor of request-scoped RPC (`stateless_http=True`). | Prevents `404 Session not found` errors and leaked session memory across Render free-tier restarts. |

---

## Service & Module Map

| Directory / Module | Purpose |
| --- | --- |
| `gateway/` | Hot-path OpenAI API (`/v1/chat/completions`), provider adapters (`groq`, `gemini`, `openrouter`, `mock`), routing, resilience, limits, guardrails, semantic cache, eval hooks, plus off-hot-path Developer Portal (`GET /`) and Control reverse proxy (`gateway/portal.py`). |
| `worker/` | Redis Streams consumer (`trace-writers`) reclaiming stale messages (`XAUTOCLAIM`) and batch-inserting trace events into Neon Postgres (`BLOCK 30000` to stay within Upstash 500K/mo limits). |
| `control/` | Control-plane APIs, Pico/HTMX/Chart.js admin UI (`/dashboard`, `/teams`, `/prompts`, `/evals`, `/traces/{id}`), 5s background eval runner (`control/evals.py`), public refund agent (`/agent`), and mounted MCP endpoint (`/mcp`). |
| `mcp_server/` | Official Python MCP SDK (`FastMCP`) exposing `spend_by_team`, `top_spender`, `team_usage`, `error_rate`, `provider_health`, and `recent_traces` in `Asia/Kolkata` time. |
| `shared/` | Centralized `pydantic-settings` config (`config.py`), `asyncpg` pool (`db.py`), Redis client (`redis.py`), circuit breaker (`breaker.py`), pricing/catalog, Verhoeff PII redactor, Gemini embeddings, templates, and IST time utilities. |
| `migrations/` | Numbered idempotent SQL migrations (`001_init.sql` through `008_orders.sql`) applied automatically on gateway startup via advisory lock. |
| `loadtest/` & `scripts/` | k6 50-VU streaming script, Postgres `overhead_report.py`, `smoke.sh`, `sdk_check.py`, `seed.py`, and CLI `create_team.py`. |
| `tests/` | Automated unit & integration tests (CI runs `pytest -q -m "not integration"` using mocked/fake backends without burning LLM quotas). |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed step-by-step build notes across Steps 1–16.
