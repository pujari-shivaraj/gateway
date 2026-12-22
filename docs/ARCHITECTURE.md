# Tomato AI Platform — Architecture Notes

## Step 1: Repository Scaffold & Health Checks

- **Two deployable web services** share `shared/` modules (`config.py`, `db.py`, `redis.py`, `health.py`):
  - **Gateway service (`Dockerfile.gateway` + `start-gateway.sh`)**: Starts the background worker (`worker.main`) alongside the single-worker `uvicorn` FastAPI server (`gateway.main`) on `$PORT`. `start-gateway.sh` waits on both PIDs (`wait -n`) and exits non-zero if either process stops so Render/Docker restarts the container.
  - **Control service (`Dockerfile.control`)**: Runs a single-worker `uvicorn` FastAPI server (`control.main`) on `$PORT`, serving `/health` and a Jinja2 HTML placeholder at `/`.
- **Configuration (`shared/config.py`)**: All environment variables are read solely in `shared/config.py` via `pydantic-settings` (`Settings` + `get_settings()`).
- **Database & Redis (`shared/db.py`, `shared/redis.py`)**: `create_db_pool` opens an `asyncpg` pool (`min_size=1` for Neon compatibility) on startup, retries once on connection errors (both during pool creation and `fetchval_with_retry` queries), and closes on shutdown. `create_redis_client` initializes `redis.asyncio` from `REDIS_URL` (supporting `rediss://` for Upstash).
- **Health endpoint (`GET /health`)**: Off the hot path. Runs `SELECT 1` on Postgres and `PING` on Redis, returning HTTP `200` with `{"status": "ok", "service": ..., "postgres": "ok", "redis": "ok"}` or HTTP `503` with the exception class name per failing dependency (and logs the non-secret error names so deploy probes are diagnosable).
- **Neon DSN compatibility (`shared/db.py`)**: `sanitize_database_url` removes `channel_binding` from `DATABASE_URL` query parameters before passing it to `asyncpg.create_pool`, because `asyncpg` forwards unrecognized query parameters as PostgreSQL `server_settings`.
- **Container TLS root CAs (`Dockerfile.gateway`, `Dockerfile.control`)**: Both `python:3.12-slim` images install `ca-certificates` so TLS connections (such as Upstash `rediss://` and HTTPS provider APIs) verify root certificates properly.

## Step 2: Render Blueprint, Neon/Upstash Tuning & Migrations

- **Render Blueprint (`render.yaml`)**: Defines `tomato-gateway` (`Dockerfile.gateway`) and `tomato-control` (`Dockerfile.control`) on `plan: free`, `region: singapore`, `branch: main`, `autoDeployTrigger: commit`, and `healthCheckPath: /health`, declaring every variable from `.env.example` with `sync: false` for secrets.
- **Neon & Upstash pool config (`shared/db.py`, `shared/redis.py`)**: `create_db_pool` configures `min_size=1`, `max_size=5`, `statement_cache_size=0` (safe for Neon PgBouncer pooling), strips `channel_binding`, and enforces SSL on non-local hosts. `create_redis_client` enforces `ssl_cert_reqs="required"` on `rediss://` URLs with socket timeouts and keepalive.
- **Idempotent SQL migrations (`scripts/migrate.py`, `migrations/001_init.sql`)**: Applies `migrations/*.sql` in filename order inside a transaction guarded by `pg_advisory_xact_lock`, recording applied filenames in `schema_migrations`. `gateway` runs migrations automatically on startup (off the hot path).
- **Smoke check & deploy guide (`scripts/smoke.sh`, `docs/DEPLOY.md`)**: `smoke.sh` verifies HTTP `200` and `"ok"` statuses on `/health` for both deployed services; `DEPLOY.md` documents Neon, Upstash, Render Blueprint setup, `cron-job.org` 10-minute warm pings, and Render log inspection.

## Step 3: Teams, API Keys, Three-Tier Auth & Eval Hooks

- **Schema (`migrations/002_teams.sql`)**: Creates `teams` (routing `policy`, `rpm`, `budget_inr`, `budget_tokens`, `blocked_topics`, `cache_threshold`, `cache_ttl_s`) and `api_keys` (`key_prefix` for display, unique SHA-256 `key_hash`, `revoked` flag).
- **Key generation & hashing (`shared/keys.py`)**: Keys are `tmt_` + `secrets.token_urlsafe(32)`; only the first 8 chars (`key_prefix`) and SHA-256 hex digest (`key_hash`) are persisted or logged—never the raw key.
- **Hot-path authentication (`gateway/auth.py`, `gateway/errors.py`)**: `require_team` parses `Authorization: Bearer <key>`, hashes it, and resolves the `Team` (`shared/models.py`) through three tiers: in-process TTL cache (30 s, bounded to 4096 entries to keep Upstash commands low) → Redis (`auth:key:<hash>`, 5 min TTL) → Postgres. Missing, malformed, unknown, or revoked keys return HTTP `401` in OpenAI's `{"error": {"message", "type", "code"}}` shape with `code: "invalid_api_key"`.
- **Test hooks (`gateway/eval_hooks.py`)**: `POST /api/eval/team` (optional `{rpm, budget_inr, blocked_topics}`, creates `"eval-<short id>"`) and `GET /api/eval/providers` (lists only real providers with configured API keys, never `"mock"`). Both return `404` unless `EVAL_HOOKS_ENABLED=true`.
- **Stub completion & smoke check (`gateway/main.py`, `scripts/smoke.sh`)**: Added an authenticated OpenAI-shaped `POST /v1/chat/completions` stub and extended `smoke.sh` to provision an eval team key and verify `200 OK` on `/v1/chat/completions`.
