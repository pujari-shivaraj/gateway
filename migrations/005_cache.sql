CREATE TABLE IF NOT EXISTS cache_entries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id UUID NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    exact_hash TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    entities TEXT[] NOT NULL DEFAULT '{}',
    response JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    hits INT NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_cache_entries_embedding_hnsw
    ON cache_entries USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_cache_entries_team_exact_hash
    ON cache_entries (team_id, exact_hash);
