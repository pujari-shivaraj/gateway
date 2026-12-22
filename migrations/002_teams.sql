CREATE TABLE IF NOT EXISTS teams (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    policy TEXT NOT NULL DEFAULT 'cheapest' CHECK (policy IN ('cheapest', 'fastest', 'best_quality')),
    rpm INT NOT NULL DEFAULT 60,
    budget_inr NUMERIC NOT NULL DEFAULT 1000,
    budget_tokens BIGINT NOT NULL DEFAULT 2000000,
    blocked_topics TEXT[] NOT NULL DEFAULT '{}',
    cache_threshold REAL NOT NULL DEFAULT 0.95,
    cache_ttl_s INT NOT NULL DEFAULT 3600,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS api_keys (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id UUID NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    revoked BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_api_keys_team_id ON api_keys (team_id);
