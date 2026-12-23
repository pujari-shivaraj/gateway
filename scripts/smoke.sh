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

check_eval_team_and_completions() {
  local team_url="${GATEWAY_URL}/api/eval/team"
  local team_response
  local team_code
  local team_body
  local api_key

  if ! team_response=$(curl -sS --max-time 60 -X POST -H "Content-Type: application/json" -d '{}' -w $'\n%{http_code}' "$team_url"); then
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
  EVAL_API_KEY="$api_key"
  echo "OK: ${team_url} created eval team key"

  local chat_url="${GATEWAY_URL}/v1/chat/completions"
  local chat_response
  local chat_code
  local chat_body
  local chat_compact

  if ! chat_response=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${api_key}" \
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

check_health "gateway" "$GATEWAY_URL"
check_health "control" "$CONTROL_URL"
check_eval_team_and_completions
check_chaos_fallbacks

echo "All smoke checks passed."
