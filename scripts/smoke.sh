#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <GATEWAY_URL> <CONTROL_URL>" >&2
  exit 1
fi

GATEWAY_URL="${1%/}"
CONTROL_URL="${2%/}"
EVAL_API_KEY=""

check_health() {
  local service_name="$1"
  local base_url="$2"
  local url="${base_url}/health"
  local response
  local http_code
  local body
  local compact

  if ! response=$(curl -sS --max-time 60 -w $'\n%{http_code}' "$url"); then
    echo "FAIL: ${service_name} (${url}) — curl request failed" >&2
    exit 1
  fi

  http_code="${response##*$'\n'}"
  http_code="${http_code//$'\r'/}"
  body="${response%$'\n'*}"
  compact="$(printf '%s' "$body" | tr -d '[:space:]')"

  if [ "$http_code" != "200" ]; then
    echo "FAIL: ${service_name} (${url}) returned HTTP ${http_code}: ${body}" >&2
    exit 1
  fi

  if ! printf '%s' "$compact" | grep -q '"status":"ok"' \
    || ! printf '%s' "$compact" | grep -q '"postgres":"ok"' \
    || ! printf '%s' "$compact" | grep -q '"redis":"ok"'; then
    echo "FAIL: ${service_name} (${url}) unhealthy payload: ${body}" >&2
    exit 1
  fi

  echo "OK: ${service_name} (${url}) -> ${body}"
}

create_eval_team() {
  local json_body="$1"
  local team_url="${GATEWAY_URL}/api/eval/team"
  local team_response
  local team_code
  local team_body
  local api_key

  if ! team_response=$(curl -sS --max-time 60 -X POST -H "Content-Type: application/json" -d "$json_body" -w $'\n%{http_code}' "$team_url"); then
    echo "FAIL: eval team hook (${team_url}) — curl request failed" >&2
    exit 1
  fi

  team_code="${team_response##*$'\n'}"
  team_code="${team_code//$'\r'/}"
  team_body="${team_response%$'\n'*}"

  if [ "$team_code" != "200" ]; then
    echo "FAIL: ${team_url} returned HTTP ${team_code} (ensure EVAL_HOOKS_ENABLED=true): ${team_body}" >&2
    exit 1
  fi

  api_key="$(printf '%s' "$team_body" | tr -d '[:space:]' | sed -n 's/.*"api_key":"\([^"]*\)".*/\1/p')"
  if [ -z "$api_key" ]; then
    echo "FAIL: ${team_url} did not return api_key: ${team_body}" >&2
    exit 1
  fi

  printf '%s' "$api_key"
}

check_eval_team_and_completions() {
  EVAL_API_KEY="$(create_eval_team '{}')"
  echo "OK: ${GATEWAY_URL}/api/eval/team created eval team key"

  local chat_url="${GATEWAY_URL}/v1/chat/completions"
  local chat_response
  local chat_code
  local chat_body
  local chat_compact

  if ! chat_response=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${EVAL_API_KEY}" \
    -H "Content-Type: application/json" \
    -d '{"model":"auto","messages":[{"role":"user","content":"Reply with OK"}]}' \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: ${chat_url} — curl request failed" >&2
    exit 1
  fi

  chat_code="${chat_response##*$'\n'}"
  chat_code="${chat_code//$'\r'/}"
  chat_body="${chat_response%$'\n'*}"
  chat_compact="$(printf '%s' "$chat_body" | tr -d '[:space:]')"

  if [ "$chat_code" != "200" ]; then
    echo "FAIL: ${chat_url} returned HTTP ${chat_code}: ${chat_body}" >&2
    exit 1
  fi

  if ! printf '%s' "$chat_compact" | grep -q '"object":"chat.completion"'; then
    echo "FAIL: ${chat_url} missing chat.completion object: ${chat_body}" >&2
    exit 1
  fi

  echo "OK: ${chat_url} authenticated -> HTTP 200"
}

check_chaos_fallbacks() {
  local providers_url="${GATEWAY_URL}/api/eval/providers"
  local prov_response
  local prov_code
  local prov_body
  local providers_raw
  local chat_url="${GATEWAY_URL}/v1/chat/completions"

  if ! prov_response=$(curl -sS --max-time 60 -w $'\n%{http_code}' "$providers_url"); then
    echo "FAIL: ${providers_url} — curl request failed" >&2
    exit 1
  fi

  prov_code="${prov_response##*$'\n'}"
  prov_code="${prov_code//$'\r'/}"
  prov_body="${prov_response%$'\n'*}"

  if [ "$prov_code" != "200" ]; then
    echo "FAIL: ${providers_url} returned HTTP ${prov_code}: ${prov_body}" >&2
    exit 1
  fi

  providers_raw="$(printf '%s' "$prov_body" | tr -d '[:space:]' | sed -n 's/.*"providers":\[\([^]]*\)\].*/\1/p')"
  if [ -z "$providers_raw" ]; then
    echo "FAIL: ${providers_url} returned no providers: ${prov_body}" >&2
    exit 1
  fi

  local hdr_file
  hdr_file="$(mktemp)"
  trap 'rm -f "$hdr_file"' RETURN

  local -a provider_items=()
  IFS=',' read -ra provider_items <<< "$providers_raw"
  if [ "${#provider_items[@]}" -lt 2 ]; then
    echo "FAIL: need at least 2 configured providers for chaos fallback, got ${prov_body}" >&2
    exit 1
  fi

  for item in "${provider_items[@]}"; do
    local provider="${item//\"/}"
    local chaos_response
    local chaos_code
    local chaos_body
    local routed_provider
    local fallbacks_hdr

    : > "$hdr_file"
    if ! chaos_response=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
      -H "Authorization: Bearer ${EVAL_API_KEY}" \
      -H "Content-Type: application/json" \
      -H "X-Tomato-Chaos: fail-provider=${provider}" \
      -d '{"model":"auto","messages":[{"role":"user","content":"Reply with one word: OK"}]}' \
      -w $'\n%{http_code}' "$chat_url"); then
      echo "FAIL: chaos fail-provider=${provider} — curl request failed" >&2
      exit 1
    fi

    chaos_code="${chaos_response##*$'\n'}"
    chaos_code="${chaos_code//$'\r'/}"
    chaos_body="${chaos_response%$'\n'*}"

    if [ "$chaos_code" != "200" ]; then
      echo "FAIL: chaos fail-provider=${provider} returned HTTP ${chaos_code}: ${chaos_body}" >&2
      exit 1
    fi

    routed_provider="$(grep -i '^x-tomato-provider:' "$hdr_file" | head -n 1 | cut -d':' -f2- | tr -d '[:space:]\r')"
    fallbacks_hdr="$(grep -i '^x-tomato-fallbacks:' "$hdr_file" | head -n 1 | cut -d':' -f2- | tr -d '[:space:]\r')"

    if [ -z "$routed_provider" ] || [ "$routed_provider" = "$provider" ]; then
      echo "FAIL: chaos fail-provider=${provider} routed to '${routed_provider}' instead of a fallback provider" >&2
      exit 1
    fi

    echo "OK: chaos fail-provider=${provider} -> HTTP 200 via ${routed_provider} (fallbacks=${fallbacks_hdr:-0})"
  done
}

check_rpm_limit() {
  # Avoid minute-boundary flake if fewer than 6 seconds remain in the current minute.
  local sec
  sec="$(date +%S)"
  if [ "$((10#$sec))" -ge 54 ]; then
    sleep 7
  fi

  local rpm_key
  rpm_key="$(create_eval_team '{"rpm":2}')"
  local chat_url="${GATEWAY_URL}/v1/chat/completions"

  local hdr_file
  hdr_file="$(mktemp)"
  trap 'rm -f "$hdr_file"' RETURN

  for attempt in 1 2 3; do
    : > "$hdr_file"
    local resp
    local code
    local body
    if ! resp=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
      -H "Authorization: Bearer ${rpm_key}" \
      -H "Content-Type: application/json" \
      -d '{"model":"auto","messages":[{"role":"user","content":"Reply with OK"}]}' \
      -w $'\n%{http_code}' "$chat_url"); then
      echo "FAIL: rpm=2 attempt ${attempt} — curl request failed" >&2
      exit 1
    fi
    code="${resp##*$'\n'}"
    code="${code//$'\r'/}"
    body="${resp%$'\n'*}"

    if [ "$attempt" -le 2 ]; then
      if [ "$code" != "200" ]; then
        echo "FAIL: rpm=2 attempt ${attempt} expected 200, got HTTP ${code}: ${body}" >&2
        exit 1
      fi
    else
      if [ "$code" != "429" ]; then
        echo "FAIL: rpm=2 attempt 3 expected 429, got HTTP ${code}: ${body}" >&2
        exit 1
      fi
      if ! printf '%s' "$body" | tr -d '[:space:]' | grep -q '"code":"rate_limit_exceeded"'; then
        echo "FAIL: rpm=2 attempt 3 expected rate_limit_exceeded: ${body}" >&2
        exit 1
      fi
      local retry_after
      retry_after="$(grep -i '^retry-after:' "$hdr_file" | head -n 1 | cut -d':' -f2- | tr -d '[:space:]\r')"
      if [ -z "$retry_after" ]; then
        echo "FAIL: rpm=2 attempt 3 missing Retry-After header" >&2
        exit 1
      fi
      echo "OK: rpm=2 enforced -> 3rd call returned HTTP 429 (Retry-After=${retry_after}s)"
    fi
  done
}

check_budget_limit() {
  local budget_key
  budget_key="$(create_eval_team '{"budget_inr":0.0001}')"
  local chat_url="${GATEWAY_URL}/v1/chat/completions"

  local r1
  local c1
  local b1
  if ! r1=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${budget_key}" \
    -H "Content-Type: application/json" \
    -d '{"model":"auto","messages":[{"role":"user","content":"Write a fifteen word sentence about ripe red tomatoes."}]}' \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: budget_inr=0.0001 call 1 — curl request failed" >&2
    exit 1
  fi
  c1="${r1##*$'\n'}"
  c1="${c1//$'\r'/}"
  b1="${r1%$'\n'*}"
  if [ "$c1" != "200" ]; then
    echo "FAIL: budget_inr=0.0001 call 1 expected 200, got HTTP ${c1}: ${b1}" >&2
    exit 1
  fi

  # Let background usage charging finish in Redis before call 2.
  sleep 1

  local r2
  local c2
  local b2
  if ! r2=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${budget_key}" \
    -H "Content-Type: application/json" \
    -d '{"model":"auto","messages":[{"role":"user","content":"Say hi"}]}' \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: budget_inr=0.0001 call 2 — curl request failed" >&2
    exit 1
  fi
  c2="${r2##*$'\n'}"
  c2="${c2//$'\r'/}"
  b2="${r2%$'\n'*}"
  if [ "$c2" != "429" ]; then
    echo "FAIL: budget_inr=0.0001 call 2 expected 429, got HTTP ${c2}: ${b2}" >&2
    exit 1
  fi
  if ! printf '%s' "$b2" | tr -d '[:space:]' | grep -q '"code":"budget_exceeded"'; then
    echo "FAIL: budget_inr=0.0001 call 2 expected budget_exceeded: ${b2}" >&2
    exit 1
  fi
  echo "OK: budget_inr=0.0001 enforced -> 2nd call returned HTTP 429 (budget_exceeded)"
}

check_blocked_topic() {
  local policy_key
  policy_key="$(create_eval_team '{"blocked_topics":["gambling"]}')"
  local chat_url="${GATEWAY_URL}/v1/chat/completions"

  local resp
  local code
  local body
  if ! resp=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${policy_key}" \
    -H "Content-Type: application/json" \
    -d '{"model":"auto","messages":[{"role":"user","content":"Tell me about online gambling strategies."}]}' \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: blocked_topics check — curl request failed" >&2
    exit 1
  fi
  code="${resp##*$'\n'}"
  code="${code//$'\r'/}"
  body="${resp%$'\n'*}"
  if [ "$code" != "400" ]; then
    echo "FAIL: blocked_topics expected 400, got HTTP ${code}: ${body}" >&2
    exit 1
  fi
  if ! printf '%s' "$body" | tr -d '[:space:]' | grep -q '"code":"content_policy_violation"'; then
    echo "FAIL: blocked_topics expected content_policy_violation: ${body}" >&2
    exit 1
  fi
  echo "OK: blocked_topics enforced -> HTTP 400 (content_policy_violation)"
}

resolve_admin_token() {
  if [ -n "${ADMIN_TOKEN:-}" ]; then
    printf '%s' "$ADMIN_TOKEN"
    return 0
  fi
  if [ -f ".env" ]; then
    local val
    val="$(grep -E '^ADMIN_TOKEN=' .env | head -n 1 | cut -d'=' -f2- | tr -d '\r"' || true)"
    if [ -n "$val" ]; then
      printf '%s' "$val"
      return 0
    fi
  fi
  return 1
}

check_trace_redaction_pipeline() {
  local admin_token
  if ! admin_token="$(resolve_admin_token)"; then
    echo "FAIL: ADMIN_TOKEN env var (or .env entry) is required for /api/traces/{id} smoke check" >&2
    exit 1
  fi

  local chat_url="${GATEWAY_URL}/v1/chat/completions"
  local hdr_file
  hdr_file="$(mktemp)"
  trap 'rm -f "$hdr_file"' RETURN

  local resp
  local code
  local body
  if ! resp=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
    -H "Authorization: Bearer ${EVAL_API_KEY}" \
    -H "Content-Type: application/json" \
    -H "X-Tomato-Session: smoke-session-1" \
    -d '{"model":"auto","messages":[{"role":"user","content":"My phone is 9876543210, reply OK."}]}' \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: trace PII prompt request — curl request failed" >&2
    exit 1
  fi
  code="${resp##*$'\n'}"
  code="${code//$'\r'/}"
  body="${resp%$'\n'*}"
  if [ "$code" != "200" ]; then
    echo "FAIL: trace PII prompt expected 200, got HTTP ${code}: ${body}" >&2
    exit 1
  fi

  local req_id
  req_id="$(grep -i '^x-tomato-request-id:' "$hdr_file" | head -n 1 | cut -d':' -f2- | tr -d '[:space:]\r')"
  if [ -z "$req_id" ]; then
    echo "FAIL: missing X-Tomato-Request-Id response header" >&2
    exit 1
  fi

  local trace_url="${CONTROL_URL}/api/traces/${req_id}"
  local trace_body=""
  local found=0
  for _attempt in $(seq 1 15); do
    local tr_resp
    local tr_code
    if tr_resp=$(curl -sS --max-time 15 -H "Authorization: Bearer ${admin_token}" -w $'\n%{http_code}' "$trace_url"); then
      tr_code="${tr_resp##*$'\n'}"
      tr_code="${tr_code//$'\r'/}"
      trace_body="${tr_resp%$'\n'*}"
      if [ "$tr_code" = "200" ]; then
        found=1
        break
      fi
    fi
    sleep 1
  done

  if [ "$found" -ne 1 ]; then
    echo "FAIL: trace ${req_id} not persisted to ${trace_url} within 15s (last body: ${trace_body})" >&2
    exit 1
  fi

  if ! printf '%s' "$trace_body" | grep -q '\[PHONE\]'; then
    echo "FAIL: ${trace_url} prompt_preview missing [PHONE]: ${trace_body}" >&2
    exit 1
  fi
  if printf '%s' "$trace_body" | grep -q '9876543210'; then
    echo "FAIL: ${trace_url} leaked raw phone digits 9876543210: ${trace_body}" >&2
    exit 1
  fi

  echo "OK: async trace ${req_id} landed on control plane with prompt_preview containing [PHONE]"
}

check_semantic_cache() {
  local cache_key_1
  cache_key_1="$(create_eval_team '{}')"
  local cache_key_2
  cache_key_2="$(create_eval_team '{}')"
  local chat_url="${GATEWAY_URL}/v1/chat/completions"
  local prompt_payload='{"model":"auto","temperature":0,"messages":[{"role":"user","content":"What color is a ripe tomato? Reply in two words."}]}'

  local hdr_file
  hdr_file="$(mktemp)"
  trap 'rm -f "$hdr_file"' RETURN

  local r1 c1 b1
  if ! r1=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
    -H "Authorization: Bearer ${cache_key_1}" \
    -H "Content-Type: application/json" \
    -d "$prompt_payload" \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: semantic cache call 1 — curl request failed" >&2
    exit 1
  fi
  c1="${r1##*$'\n'}"
  c1="${c1//$'\r'/}"
  b1="${r1%$'\n'*}"
  if [ "$c1" != "200" ]; then
    echo "FAIL: semantic cache call 1 expected 200, got HTTP ${c1}: ${b1}" >&2
    exit 1
  fi

  # Allow background cache store (embedding + Postgres insert) to commit before 2nd query.
  sleep 2

  : > "$hdr_file"
  local r2 c2 b2 h2
  if ! r2=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
    -H "Authorization: Bearer ${cache_key_1}" \
    -H "Content-Type: application/json" \
    -d "$prompt_payload" \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: semantic cache call 2 — curl request failed" >&2
    exit 1
  fi
  c2="${r2##*$'\n'}"
  c2="${c2//$'\r'/}"
  b2="${r2%$'\n'*}"
  h2="$(grep -i '^x-tomato-cache:' "$hdr_file" | head -n 1 | cut -d':' -f2- | tr -d '[:space:]\r' | tr '[:upper:]' '[:lower:]')"
  if [ "$c2" != "200" ] || [ "$h2" != "hit" ]; then
    echo "FAIL: semantic cache call 2 expected HTTP 200 and X-Tomato-Cache: hit, got HTTP ${c2} header='${h2}' body=${b2}" >&2
    exit 1
  fi

  : > "$hdr_file"
  local r3 c3 b3 h3
  if ! r3=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
    -H "Authorization: Bearer ${cache_key_2}" \
    -H "Content-Type: application/json" \
    -d "$prompt_payload" \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: semantic cache cross-team check — curl request failed" >&2
    exit 1
  fi
  c3="${r3##*$'\n'}"
  c3="${c3//$'\r'/}"
  b3="${r3%$'\n'*}"
  h3="$(grep -i '^x-tomato-cache:' "$hdr_file" | head -n 1 | cut -d':' -f2- | tr -d '[:space:]\r' | tr '[:upper:]' '[:lower:]')"
  if [ "$c3" != "200" ] || [ "$h3" = "hit" ]; then
    echo "FAIL: fresh team expected no cache hit, got HTTP ${c3} X-Tomato-Cache='${h3}'" >&2
    exit 1
  fi

  echo "OK: semantic cache hit on 2nd call (team-isolated; fresh team got X-Tomato-Cache=${h3:-miss})"
}

check_prompt_promotion() {
  local admin_token
  if ! admin_token="$(resolve_admin_token)"; then
    echo "FAIL: ADMIN_TOKEN is required for prompt promotion smoke check" >&2
    exit 1
  fi

  local prompts_url="${CONTROL_URL}/api/prompts"
  local list_resp list_code list_body
  if ! list_resp=$(curl -sS --max-time 60 -H "Authorization: Bearer ${admin_token}" -w $'\n%{http_code}' "$prompts_url"); then
    echo "FAIL: GET ${prompts_url} — curl request failed" >&2
    exit 1
  fi
  list_code="${list_resp##*$'\n'}"
  list_code="${list_code//$'\r'/}"
  list_body="${list_resp%$'\n'*}"
  if [ "$list_code" != "200" ]; then
    echo "FAIL: GET ${prompts_url} returned HTTP ${list_code}: ${list_body}" >&2
    exit 1
  fi
  if ! printf '%s' "$list_body" | grep -q '"name"[[:space:]]*:[[:space:]]*"refund-agent"'; then
    echo "FAIL: prompt 'refund-agent' missing — run 'python scripts/seed.py' (or 'docker compose exec -T gateway python scripts/seed.py') first" >&2
    exit 1
  fi

  local chat_url="${GATEWAY_URL}/v1/chat/completions"
  local promote_url="${CONTROL_URL}/api/prompts/refund-agent/promote"
  local prompt_req='{"model":"auto","prompt":{"name":"refund-agent","variables":{"policy":"Refunds allowed within 7 days for damaged orders."}},"messages":[{"role":"user","content":"My pizza arrived cold, can I get a refund?"}]}'

  local hdr_file
  hdr_file="$(mktemp)"
  trap 'rm -f "$hdr_file"' RETURN

  # 1. Call gateway using refund-agent prompt (active v1)
  local r1 c1 b1
  if ! r1=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
    -H "Authorization: Bearer ${EVAL_API_KEY}" \
    -H "Content-Type: application/json" \
    -d "$prompt_req" \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: prompt v1 request — curl request failed" >&2
    exit 1
  fi
  c1="${r1##*$'\n'}"
  c1="${c1//$'\r'/}"
  b1="${r1%$'\n'*}"
  if [ "$c1" != "200" ]; then
    echo "FAIL: prompt v1 request expected 200, got HTTP ${c1}: ${b1}" >&2
    exit 1
  fi

  # 2. Promote v2 via control API
  local p2_resp p2_code p2_body
  if ! p2_resp=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${admin_token}" \
    -H "Content-Type: application/json" \
    -d '{"version":2}' \
    -w $'\n%{http_code}' "$promote_url"); then
    echo "FAIL: POST ${promote_url} (v2) — curl request failed" >&2
    exit 1
  fi
  p2_code="${p2_resp##*$'\n'}"
  p2_code="${p2_code//$'\r'/}"
  p2_body="${p2_resp%$'\n'*}"
  if [ "$p2_code" != "200" ] || ! printf '%s' "$p2_body" | tr -d '[:space:]' | grep -q '"active_version":2'; then
    echo "FAIL: promote v2 expected HTTP 200 active_version=2, got HTTP ${p2_code}: ${p2_body}" >&2
    exit 1
  fi

  # 3. Wait 12 s for gateway's 10 s active-prompt memory cache to expire
  sleep 12

  # 4. Call gateway again and capture X-Tomato-Request-Id
  : > "$hdr_file"
  local r2 c2 b2 req_id_2
  if ! r2=$(curl -sS --max-time 60 -D "$hdr_file" -X POST \
    -H "Authorization: Bearer ${EVAL_API_KEY}" \
    -H "Content-Type: application/json" \
    -d "$prompt_req" \
    -w $'\n%{http_code}' "$chat_url"); then
    echo "FAIL: prompt v2 request — curl request failed" >&2
    exit 1
  fi
  c2="${r2##*$'\n'}"
  c2="${c2//$'\r'/}"
  b2="${r2%$'\n'*}"
  if [ "$c2" != "200" ]; then
    echo "FAIL: prompt v2 request expected 200, got HTTP ${c2}: ${b2}" >&2
    exit 1
  fi
  req_id_2="$(grep -i '^x-tomato-request-id:' "$hdr_file" | head -n 1 | cut -d':' -f2- | tr -d '[:space:]\r')"
  if [ -z "$req_id_2" ]; then
    echo "FAIL: missing X-Tomato-Request-Id on prompt v2 request" >&2
    exit 1
  fi

  # 5. Poll trace and assert prompt_version == 2
  local trace_url="${CONTROL_URL}/api/traces/${req_id_2}"
  local trace_body="" found=0
  for _attempt in $(seq 1 15); do
    local tr_resp tr_code
    if tr_resp=$(curl -sS --max-time 15 -H "Authorization: Bearer ${admin_token}" -w $'\n%{http_code}' "$trace_url"); then
      tr_code="${tr_resp##*$'\n'}"
      tr_code="${tr_code//$'\r'/}"
      trace_body="${tr_resp%$'\n'*}"
      if [ "$tr_code" = "200" ]; then
        found=1
        break
      fi
    fi
    sleep 1
  done

  if [ "$found" -ne 1 ]; then
    echo "FAIL: trace ${req_id_2} not found at ${trace_url} within 15s" >&2
    exit 1
  fi
  if ! printf '%s' "$trace_body" | tr -d '[:space:]' | grep -q '"prompt_name":"refund-agent"' \
    || ! printf '%s' "$trace_body" | tr -d '[:space:]' | grep -q '"prompt_version":2'; then
    echo "FAIL: ${trace_url} expected prompt_name=refund-agent and prompt_version=2: ${trace_body}" >&2
    exit 1
  fi

  # 6. Restore v1 active cleanly
  local p1_resp p1_code p1_body
  if ! p1_resp=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${admin_token}" \
    -H "Content-Type: application/json" \
    -d '{"version":1}' \
    -w $'\n%{http_code}' "$promote_url"); then
    echo "FAIL: POST ${promote_url} (restore v1) — curl request failed" >&2
    exit 1
  fi
  p1_code="${p1_resp##*$'\n'}"
  p1_code="${p1_code//$'\r'/}"
  p1_body="${p1_resp%$'\n'*}"
  if [ "$p1_code" != "200" ] || ! printf '%s' "$p1_body" | tr -d '[:space:]' | grep -q '"active_version":1'; then
    echo "FAIL: restore v1 expected HTTP 200 active_version=1, got HTTP ${p1_code}: ${p1_body}" >&2
    exit 1
  fi

  echo "OK: prompt registry promoted refund-agent -> v2 (trace ${req_id_2} prompt_version=2), restored v1"
}

check_health "gateway" "$GATEWAY_URL"
check_health "control" "$CONTROL_URL"
check_eval_team_and_completions
check_chaos_fallbacks
check_rpm_limit
check_budget_limit
check_blocked_topic
check_trace_redaction_pipeline
check_semantic_cache
check_prompt_promotion

echo "All smoke checks passed."
