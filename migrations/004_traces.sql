CREATE TABLE IF NOT EXISTS traces (
    request_id TEXT PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    team_id UUID,
    key_id UUID,
    session_id TEXT,
    policy TEXT,
    model_requested TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    model_used TEXT NOT NULL DEFAULT '',
    status_code INT NOT NULL,
    error_code TEXT,
    stream BOOLEAN NOT NULL DEFAULT FALSE,
    tokens_in INT NOT NULL DEFAULT 0,
    tokens_out INT NOT NULL DEFAULT 0,
    usage_estimated BOOLEAN NOT NULL DEFAULT FALSE,
    cost_inr NUMERIC(16, 6) NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION,
    ttft_ms DOUBLE PRECISION,
    provider_ms DOUBLE PRECISION,
    overhead_ms DOUBLE PRECISION,
    cache_hit BOOLEAN,
    fallbacks INT NOT NULL DEFAULT 0,
    chaos BOOLEAN NOT NULL DEFAULT FALSE,
    redactions JSONB NOT NULL DEFAULT '{}'::jsonb,
    schema_repaired BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_name TEXT,
    prompt_version INT,
    prompt_preview TEXT NOT NULL DEFAULT '',
    response_preview TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces (ts DESC);
CREATE INDEX IF NOT EXISTS idx_traces_team_ts ON traces (team_id, ts DESC);
