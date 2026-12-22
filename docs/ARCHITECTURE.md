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
