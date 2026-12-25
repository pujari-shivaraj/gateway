"""Background eval runner and deterministic scorers for comparing prompt versions and models (off the hot path)."""

import asyncio
import json
import logging
import re
import time
from typing import Any
from uuid import UUID

import asyncpg
import httpx

from shared.catalog import build_catalog, find_catalog_entry
from shared.config import Settings, get_settings
from shared.pricing import cost_inr

logger = logging.getLogger("tomato.evals")

# Long 30-min fallback lets Neon auto-suspend when idle; POST /evals/runs wakes eval_wake_event immediately.
POLL_INTERVAL_SECONDS = 1800.0
EVAL_CONCURRENCY = 2
DEFAULT_PROVIDER_PACE_SECONDS = 2.2

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

CLAIM_NEXT_RUN_SQL = """
SELECT r.id, r.dataset_id, r.config, d.name AS dataset_name, d.prompt_name
FROM eval_runs r
JOIN eval_datasets d ON d.id = r.dataset_id
WHERE r.status = 'queued'
ORDER BY r.created_at ASC
FOR UPDATE OF r SKIP LOCKED
LIMIT 1
"""

FETCH_RUN_CASES_SQL = """
SELECT id, case_key, variables, input, expected, scorer
FROM eval_cases
WHERE dataset_id = $1
ORDER BY created_at ASC, id ASC
"""

INSERT_EVAL_RESULT_SQL = """
INSERT INTO eval_results (
    run_id,
    case_id,
    prompt_version,
    model,
    output,
    score,
    latency_ms,
    cost_inr,
    tokens_in,
    tokens_out,
    error
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
"""


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except ValueError:
            return val
    return val


def _extract_json_dict(output: str) -> dict[str, Any] | None:
    """Parse assistant output JSON object (stripping optional markdown fences)."""
    raw = output.strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = _CODE_FENCE_RE.match(raw)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(1).strip())
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _values_match(actual: Any, expected: Any) -> bool:
    """Compare individual JSON field values cleanly across str/num/bool."""
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(actual, bool):
            return False
        try:
            return abs(float(actual) - float(expected)) <= 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(expected, str):
        if actual is None:
            return False
        return str(actual).strip().lower() == expected.strip().lower()
    return actual == expected


def score_output(output: str, expected: Any, scorer: str) -> float:
    """Score assistant output in [0.0, 1.0] using exact, contains, or json_field."""
    exp = _parse_json_maybe(expected)
    text = output or ""

    if scorer == "exact":
        if isinstance(exp, dict):
            target = str(exp.get("value") if "value" in exp else exp.get("text", ""))
        else:
            target = str(exp or "")
        return 1.0 if text.strip().lower() == target.strip().lower() else 0.0

    if scorer == "contains":
        if isinstance(exp, dict):
            substrings = exp.get("substrings") if isinstance(exp.get("substrings"), list) else list(exp.values())
        elif isinstance(exp, list):
            substrings = exp
        else:
            substrings = [str(exp)] if exp is not None else []
        needed = [str(item).strip().lower() for item in substrings if str(item).strip()]
        if not needed:
            return 0.0
        lowered = text.lower()
        return 1.0 if all(sub in lowered for sub in needed) else 0.0

    if scorer == "json_field":
        parsed = _extract_json_dict(text)
        if parsed is None or not isinstance(exp, dict) or not exp:
            return 0.0
        fields = exp["fields"] if (isinstance(exp.get("fields"), dict) and len(exp) == 1) else exp
        if not fields:
            return 0.0
        for key, exp_val in fields.items():
            if key not in parsed or not _values_match(parsed[key], exp_val):
                return 0.0
        return 1.0

    raise ValueError(f"Unsupported scorer: {scorer}")


def _provider_bucket(model: str, settings: Settings) -> str:
    """Identify which upstream provider backs a model for per-provider RPM pacing."""
    if model == "mock":
        return "mock"
    entry = find_catalog_entry(build_catalog(settings), model)
    if entry is not None:
        return entry.provider
    if ":" in model or "/" in model:
        if model.endswith(":free"):
            return "openrouter"
        if "gemini" in model.lower():
            return "gemini"
        return "groq"
    return "default"


class _ProviderPacer:
    """Serialized per-provider rate spacer staying inside free-tier RPM limits."""

    def __init__(self, pace_seconds: float) -> None:
        self.pace_seconds = max(0.0, pace_seconds)
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_at: dict[str, float] = {}

    async def wait_slot(self, bucket: str) -> None:
        if self.pace_seconds <= 0.0 or bucket == "mock":
            return
        lock = self._locks.setdefault(bucket, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            prev = self._last_at.get(bucket)
            if prev is not None:
                wait_for = self.pace_seconds - (now - prev)
                if wait_for > 0:
                    await asyncio.sleep(wait_for)
            self._last_at[bucket] = time.monotonic()


async def claim_next_queued_run(pool) -> dict[str, Any] | None:
    """Claim one queued eval run via SELECT ... FOR UPDATE SKIP LOCKED and mark it running."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(CLAIM_NEXT_RUN_SQL)
            if row is None:
                return None
            run_data = dict(row)
            await conn.execute(
                "UPDATE eval_runs SET status = 'running' WHERE id = $1",
                run_data["id"],
            )
            cases = await conn.fetch(FETCH_RUN_CASES_SQL, run_data["dataset_id"])

    cfg = _parse_json_maybe(run_data.get("config"))
    if not isinstance(cfg, dict):
        cfg = {}
    return {
        "id": run_data["id"],
        "dataset_id": run_data["dataset_id"],
        "dataset_name": str(run_data["dataset_name"]),
        "prompt_name": str(run_data["prompt_name"]),
        "config": cfg,
        "cases": [dict(c) for c in cases],
    }


async def _evaluate_single_cell(
    *,
    http_client: httpx.AsyncClient,
    gateway_url: str,
    eval_runner_key: str,
    prompt_name: str,
    case: dict[str, Any],
    version: int,
    model: str,
    settings: Settings,
    semaphore: asyncio.Semaphore,
    pacer: _ProviderPacer,
) -> tuple[Any, ...]:
    """Call gateway for one (case, version, model) tuple and return an INSERT_EVAL_RESULT_SQL row."""
    variables = _parse_json_maybe(case.get("variables"))
    if not isinstance(variables, dict):
        variables = {}
    case_input = str(case.get("input") or "").strip() or "Evaluate this order and return JSON."
    endpoint = f"{gateway_url.rstrip('/')}/v1/chat/completions"

    payload = {
        "model": model,
        "prompt": {
            "name": prompt_name,
            "version": int(version),
            "variables": variables,
        },
        "messages": [{"role": "user", "content": case_input}],
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {eval_runner_key}",
        "Content-Type": "application/json",
        "X-Tomato-Cache": "off",
    }

    bucket = _provider_bucket(model, settings)
    async with semaphore:
        await pacer.wait_slot(bucket)
        t0 = time.monotonic()
        try:
            resp = await http_client.post(endpoint, headers=headers, json=payload)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
        except (httpx.HTTPError, TimeoutError) as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return (
                None,
                case["id"],
                int(version),
                model,
                "",
                0.0,
                round(elapsed_ms, 2),
                0.0,
                0,
                0,
                f"Gateway request failed: {type(exc).__name__}",
            )

    raw_lat_hdr = resp.headers.get("x-tomato-latency-ms")
    try:
        latency_ms = float(raw_lat_hdr) if raw_lat_hdr else elapsed_ms
    except ValueError:
        latency_ms = elapsed_ms

    if resp.status_code >= 400:
        err_msg = resp.text[:300]
        try:
            err_body = resp.json()
            if isinstance(err_body, dict) and isinstance(err_body.get("error"), dict):
                err_msg = str(err_body["error"].get("message") or err_msg)[:300]
        except ValueError:
            pass
        return (
            None,
            case["id"],
            int(version),
            model,
            "",
            0.0,
            round(latency_ms, 2),
            0.0,
            0,
            0,
            f"HTTP {resp.status_code}: {err_msg}",
        )

    data = resp.json()
    choices = data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else {}
    output = str(msg.get("content") or "")

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    tokens_in = int(usage.get("prompt_tokens") or 0)
    tokens_out = int(usage.get("completion_tokens") or 0)

    raw_cost_hdr = resp.headers.get("x-tomato-cost-inr")
    if raw_cost_hdr is not None:
        try:
            cell_cost = float(raw_cost_hdr)
        except ValueError:
            cell_cost = cost_inr(model, tokens_in, tokens_out, settings.USD_INR_RATE)
    else:
        cell_cost = cost_inr(model, tokens_in, tokens_out, settings.USD_INR_RATE)

    score = score_output(output, case["expected"], str(case["scorer"]))
    return (
        None,
        case["id"],
        int(version),
        model,
        output,
        float(score),
        round(latency_ms, 2),
        round(cell_cost, 6),
        tokens_in,
        tokens_out,
        None,
    )


async def execute_claimed_run(
    pool,
    run: dict[str, Any],
    *,
    http_client: httpx.AsyncClient,
    settings: Settings | None = None,
    pace_seconds: float | None = None,
) -> str:
    """Execute every case x version x model at concurrency 2, insert eval_results, and finalize run status."""
    cfg_settings = settings or get_settings()
    run_id = run["id"]
    runner_key = cfg_settings.EVAL_RUNNER_KEY.strip()
    if not runner_key:
        await pool.execute(
            "UPDATE eval_runs SET status = 'failed', finished_at = NOW() WHERE id = $1",
            run_id,
        )
        logger.error("Eval run %s failed: EVAL_RUNNER_KEY is not configured.", run_id)
        return "failed"

    versions = [int(v) for v in (run["config"].get("versions") or [])]
    models = [str(m).strip() for m in (run["config"].get("models") or []) if str(m).strip()]
    cases = run.get("cases") or []
    if not versions or not models or not cases:
        await pool.execute(
            "UPDATE eval_runs SET status = 'failed', finished_at = NOW() WHERE id = $1",
            run_id,
        )
        return "failed"

    semaphore = asyncio.Semaphore(EVAL_CONCURRENCY)
    pacer = _ProviderPacer(
        DEFAULT_PROVIDER_PACE_SECONDS if pace_seconds is None else pace_seconds
    )

    tasks = [
        _evaluate_single_cell(
            http_client=http_client,
            gateway_url=cfg_settings.GATEWAY_URL,
            eval_runner_key=runner_key,
            prompt_name=run["prompt_name"],
            case=case,
            version=version,
            model=model,
            settings=cfg_settings,
            semaphore=semaphore,
            pacer=pacer,
        )
        for version in versions
        for model in models
        for case in cases
    ]

    try:
        raw_rows = await asyncio.gather(*tasks)
        result_rows = [(run_id, *row[1:]) for row in raw_rows]
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.executemany(INSERT_EVAL_RESULT_SQL, result_rows)
                await conn.execute(
                    "UPDATE eval_runs SET status = 'done', finished_at = NOW() WHERE id = $1",
                    run_id,
                )
        logger.info("Completed eval run %s (%d results)", run_id, len(result_rows))
        return "done"
    except Exception as exc:  # noqa: BLE001 - ensure claimed run transitions out of running
        logger.exception("Eval run %s failed: %s", run_id, type(exc).__name__)
        try:
            await pool.execute(
                "UPDATE eval_runs SET status = 'failed', finished_at = NOW() WHERE id = $1",
                run_id,
            )
        except Exception:  # noqa: BLE001
            pass
        return "failed"


async def process_one_queued_run(
    pool,
    *,
    http_client: httpx.AsyncClient,
    settings: Settings | None = None,
    pace_seconds: float | None = None,
) -> UUID | str | None:
    """Claim at most one queued run, execute it, and return run_id (or None if queue empty)."""
    run = await claim_next_queued_run(pool)
    if run is None:
        return None
    await execute_claimed_run(
        pool,
        run,
        http_client=http_client,
        settings=settings,
        pace_seconds=pace_seconds,
    )
    return run["id"]


async def _wait_for_stop_or_wake(
    stop_event: asyncio.Event,
    wake_event: asyncio.Event | None,
    timeout_s: float,
) -> None:
    """Wait until stop_event, wake_event, or timeout_s expires without leaking pending tasks."""
    if wake_event is None:
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=timeout_s)
        except TimeoutError:
            return
        return

    stop_task = asyncio.create_task(stop_event.wait())
    wake_task = asyncio.create_task(wake_event.wait())
    try:
        _done, pending = await asyncio.wait(
            {stop_task, wake_task},
            timeout=timeout_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    except asyncio.CancelledError:
        for task in (stop_task, wake_task):
            task.cancel()
        await asyncio.gather(stop_task, wake_task, return_exceptions=True)
        raise


async def run_eval_loop(
    app,
    *,
    poll_interval_s: float = POLL_INTERVAL_SECONDS,
    stop_event: asyncio.Event | None = None,
    wake_event: asyncio.Event | None = None,
) -> None:
    """Background loop claiming queued eval runs on wakeup (plus infrequent fallback poll)."""
    event = stop_event or getattr(app.state, "eval_stop_event", None) or asyncio.Event()
    wake = wake_event or getattr(app.state, "eval_wake_event", None)
    while not event.is_set():
        pool = getattr(app.state, "db_pool", None)
        http_client = getattr(app.state, "eval_http_client", None)
        settings = getattr(app.state, "settings", None) or get_settings()
        if wake is not None:
            wake.clear()
        if pool is not None and http_client is not None:
            try:
                while not event.is_set():
                    processed = await process_one_queued_run(
                        pool,
                        http_client=http_client,
                        settings=settings,
                    )
                    if processed is None:
                        break
            except (asyncpg.UndefinedTableError, AttributeError, NotImplementedError):
                # Test stubs (e.g. FakePool without eval tables) or pre-migration boot safely sleep.
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Eval runner poll skipped (%s)", type(exc).__name__)
        await _wait_for_stop_or_wake(event, wake, poll_interval_s)
