# Deploying Tomato AI Platform to Render (Free Tier)

This guide walks through setting up Neon (Postgres + pgvector), Upstash (Redis), the Render Blueprint (`render.yaml`), `cron-job.org` keep-warm pings, and reading Render logs.

---

## 1. Create Neon Database (Postgres + pgvector)

1. Sign in to [Neon Console](https://console.neon.tech/) and click **Create a project**.
2. Choose region **AWS Asia Pacific (Singapore)** (`aws-ap-southeast-1`) so it sits in the same region as Render (`region: singapore`).
3. Once created, click **Connect** and copy the **Connection string** (starts with `postgresql://...`).
   - Either the pooled (`-pooler`) or direct connection string works: `shared/db.py` sets `statement_cache_size=0`, requires SSL, and strips `channel_binding=require` automatically.
   - `tomato-gateway` automatically runs `migrations/001_init.sql` (`CREATE EXTENSION IF NOT EXISTS vector;`) on startup.

---

## 2. Create Upstash Redis

1. Sign in to [Upstash Console](https://console.upstash.com/) and click **Create Database**.
2. Choose **Region:** **Singapore (`ap-southeast-1`)**.
3. Open the database details and copy the **TCP (`rediss://...`)** connection URL (from the **Connect** / `redis-py` snippet).
   - **Important:** It must start with **`rediss://`** (two `s` characters for TLS). Do **not** paste the `https://...` REST URL or `redis://` CLI flag format.

---

## 3. Deploy Using the Render Blueprint (`render.yaml`)

> If you created manual test web services earlier on Render, delete them first so you don't hit duplicate service names or free-tier limits.

1. Push your latest `main` branch (containing `render.yaml`) to GitHub.
2. Open the [Render Dashboard](https://dashboard.render.com/) and click **New +** → **Blueprint**.
3. Select your repository (`pujari-shivaraj/gateway`) and branch `main`.
4. Render detects `render.yaml` and shows two services in `singapore` (`free` plan):
   - `tomato-gateway` (`Dockerfile.gateway`)
   - `tomato-control` (`Dockerfile.control`)
5. Fill in the prompted `sync: false` secrets (next section), then click **Apply**.

---

## 4. Which Environment Variables to Paste Where

Every variable from `.env.example` is declared in `render.yaml`. Non-secret defaults (`GROQ_MODELS`, `GEMINI_MODELS`, `OPENROUTER_MODELS`, `GEMINI_EMBED_MODEL`, `USD_INR_RATE`, `EVAL_HOOKS_ENABLED`, `MOCK_DELAY_MS`, `PORT`) are pre-filled.

Paste these secret / environment-specific values when Render asks (or under **Service → Environment**):

| Variable | Paste in `tomato-gateway` | Paste in `tomato-control` | Value |
| :--- | :--- | :--- | :--- |
| `DATABASE_URL` | Yes | Yes | Your **Neon** `postgresql://...` URL |
| `REDIS_URL` | Yes | Yes | Your **Upstash** `rediss://...` URL |
| `GROQ_API_KEY` | Yes | Yes | Your Groq API key |
| `GEMINI_API_KEY` | Yes | Yes | Your Google AI Studio API key |
| `OPENROUTER_API_KEY` | Yes | Yes | Your OpenRouter API key |
| `ADMIN_TOKEN` | Yes | Yes | Same random secret string on both services |
| `GATEWAY_URL` | Pre-set (`http://localhost:8000`) | **Yes** | Live URL of `tomato-gateway` (e.g. `https://tomato-gateway.onrender.com`) |

> **Tip for `GATEWAY_URL` on `tomato-control`:** Render assigns each service's exact `https://<service>.onrender.com` URL when the Blueprint creates the services. Copy `tomato-gateway`'s URL from its header, paste it into `tomato-control` → **Environment** → `GATEWAY_URL`, and save.
>
> **For evaluation / grading:** Set `EVAL_HOOKS_ENABLED` to `true` on `tomato-gateway` when test hooks are required.

---

## 5. Keep Free Tier Alive Without Exceeding Monthly Quotas

Render free web services grant **`750` shared instance-hours/month per workspace** and spin down after `15` minutes idle; Neon free grants **`100` CU-hours/month** (`5`-minute auto-suspend); Upstash grants **`500,000` commands/month**.

Keep **`tomato-gateway`** warm 24/7 while letting **`tomato-control`** and **Neon** sleep cleanly between visits:

1. Sign in to [cron-job.org](https://cron-job.org/) and click **Create cronjob**.
2. **One Keep-Warm Job (Gateway only):**
   - **Title:** `Tomato Gateway Keep-Warm`
   - **URL:** `https://<your-tomato-gateway>.onrender.com/health`
   - **Schedule:** **Custom** → Minutes **`0, 13, 26, 39, 52`** (`*/13 * * * *`)
   - **Request method:** `GET`
3. Why this stays safe through month-end:
   - **Render:** `1` always-warm service uses `<= 744 hrs/mo` (`< 750` workspace cap), while `tomato-control` sleeps until clicked (`0` idle hours; gateway waits up to `70 s` for control cold starts). Delete any other unused services on the workspace.
   - **Neon:** Every ping gap is `8–13` minutes (`> 5 min` Neon suspend), so Neon auto-sleeps between pings (`~77 CU-hours/mo` at `0.25 CU`), and `eval_loop` waits for instant `asyncio.Event` wakeups rather than polling Postgres every `5 s`.
   - **Upstash:** ~`3.3K` health `PING`s/mo + `~89K` idle `worker` `XREADGROUP BLOCK 30000` calls/mo fits easily under `500K/mo`.

---

## 6. How to Read Render Logs & Run Smoke Checks

1. In Render Dashboard, open **`tomato-gateway`** → **Logs** (left sidebar).
   - **Healthy boot:**
     - `Applied migrations: 001_init.sql` (on first boot; silent on subsequent boots once tracked in `schema_migrations`)
     - `INFO tomato.worker: worker alive` (every 60 s)
     - `INFO: ... - "GET /health HTTP/1.1" 200 OK`
   - **Failing dependency (`503`):**
     - Look for `gateway health check failed: postgres=<status> redis=<status>` (e.g. `postgres=ok redis=ConnectionError(SSLCertVerificationError)` or `ConnectionError(ConnectionRefusedError)`).
2. Run the smoke script against both live URLs (from Git Bash / WSL / Linux / macOS):
   ```bash
   bash scripts/smoke.sh https://<your-tomato-gateway>.onrender.com https://<your-tomato-control>.onrender.com
   ```
   Wait up to 60 s if a service was asleep; both checks print `OK:` and end with `All smoke checks passed.`.
