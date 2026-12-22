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
