# Tomato AI Platform — rules for the AI assistant

## What we are building
An internal LLM gateway for "Tomato": an OpenAI-compatible API that routes
requests to Groq, Gemini and OpenRouter with fallback, caching, guardrails,
budgets, a prompt registry, evals and tracing. A refund-resolution agent uses
it as a demo. It is graded by automated tests against the LIVE link and by a
20-minute code walkthrough, so I must understand every line. Keep code simple.

## Hard contract (never change these names or shapes)
- POST /v1/chat/completions: OpenAI request/response format. `stream: true`
  returns SSE `data: {...}` chunks ending with `data: [DONE]`. `tools` and
  `tool_calls` supported. Key in `Authorization: Bearer <key>`.
- Header `X-Tomato-Chaos: fail-provider=<name>`: that provider fails for this
  request only; the request must still succeed via fallback.
- POST /api/eval/team, optional body {"rpm", "budget_inr", "blocked_topics"}:
  creates a team with one key, returns {"api_key": "..."}.
- GET /api/eval/providers returns {"providers": ["groq", "gemini", "openrouter"]}
  (real providers only, never "mock").
- Test hooks work only when EVAL_HOOKS_ENABLED=true.
- Any model name the gateway does not know, including "auto", routes by the
  team's policy.
- Errors use the OpenAI shape {"error": {"message", "type", "code"}} with the
  right HTTP status (401, 400, 422, 429, 502).

## Architecture
- Two Render web services from one repo:
  - gateway service: gateway/ (data plane) plus worker/ (trace consumer) as a
    second process in the same container, started by start-gateway.sh.
  - control service: control/ (control-plane API, admin UI, dashboard, prompt
    registry, eval runner background loop, refund agent page).
- Postgres is Neon with pgvector. Redis is Upstash over TCP (rediss://).
- Hot path = everything inside /v1/chat/completions until the last byte is
  sent. Trace writing, budget persistence and latency stats run AFTER, in
  background tasks, and must never block or fail the request.

## Stack
Python 3.12, FastAPI, uvicorn, httpx (async), asyncpg (raw SQL, no ORM),
redis-py asyncio, pydantic v2, jsonschema, Jinja2 + HTMX + Chart.js (CDN),
pytest + pytest-asyncio + respx. Ask me before adding any other library.

## Repo layout
gateway/  control/  worker/  shared/ (config, db, redis, pricing, pii)
migrations/ (numbered .sql files)  tests/  loadtest/  scripts/  docs/
Dockerfile.gateway  Dockerfile.control  docker-compose.yml  render.yaml
start-gateway.sh  .env.example

## Env vars (read only in shared/config.py; all listed in .env.example)
DATABASE_URL, REDIS_URL, GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY,
GROQ_MODELS, GEMINI_MODELS, OPENROUTER_MODELS (comma-separated model IDs),
GEMINI_EMBED_MODEL, USD_INR_RATE, EVAL_HOOKS_ENABLED, ADMIN_TOKEN,
GATEWAY_URL, CONTROL_URL, EVAL_RUNNER_KEY, AGENT_API_KEY, MOCK_DELAY_MS, PORT

## Free-tier rules
- Render free: 0.1 CPU, 512 MB RAM. One uvicorn worker. No local ML models.
- Upstash: 500K commands a month. Cache key, team and policy config in process
  memory for 30 s. Use pipelines. No Redis call that is not needed.
- Neon sleeps after 5 min idle: asyncpg pool min_size=1, retry once on
  connection errors.
- LLM free tiers are tiny: pytest NEVER calls real providers. Use respx or the
  mock provider.

## Coding rules
- Small functions, type hints, and a docstring at the top of every module
  saying what it does and whether it is on the hot path.
- No secrets in code, logs or git. Log key IDs, never keys.
- Every feature gets pytest tests. Run `pytest -q` before saying you are done.
- Do not refactor unrelated code. Do not rename contract endpoints.
- If my prompt is ambiguous or conflicts with these rules, ask first.

## When you finish every task, reply with
1. Files changed.
2. The design in plain English, as if teaching a beginner.
3. Exact commands for me to verify it locally and on the live link.
4. Three questions an interviewer could ask about this code, with short answers.
Also append a short section for the task to docs/ARCHITECTURE.md.