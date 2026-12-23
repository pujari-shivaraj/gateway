ALTER TABLE teams DROP CONSTRAINT IF EXISTS teams_policy_check;

ALTER TABLE teams
    ADD CONSTRAINT teams_policy_check
    CHECK (policy IN ('cheapest', 'fastest', 'best_quality', 'mock'));
