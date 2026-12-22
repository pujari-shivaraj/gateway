# Tomato AI Platform

Internal OpenAI-compatible LLM gateway, control plane, observability pipeline, prompt/evals system, and reference refund agent.

## Local Development (Step 1 Scaffold)

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Start Postgres (`pgvector`), Redis, Gateway (`:8000`), and Control Plane (`:8001`):
   ```bash
   docker compose up --build
   ```
3. Verify health endpoints:
   ```bash
   curl http://localhost:8000/health
   curl http://localhost:8001/health
   ```
4. Run unit tests:
   ```bash
   pytest -q
   ```

## Services

- **gateway** (`:8000`): Data-plane FastAPI service + background worker (`start-gateway.sh`).
- **control** (`:8001`): Control-plane FastAPI service + Jinja2 UI.
- **postgres**: `pgvector/pgvector:pg16`.
- **redis**: `redis:7`.
