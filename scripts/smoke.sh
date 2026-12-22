#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <GATEWAY_URL> <CONTROL_URL>" >&2
  exit 1
fi

GATEWAY_URL="${1%/}"
CONTROL_URL="${2%/}"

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
  echo "OK: ${team_url} created eval team key"

  local chat_url="${GATEWAY_URL}/v1/chat/completions"
  local chat_response
  local chat_code
  local chat_body
  local chat_compact

  if ! chat_response=$(curl -sS --max-time 60 -X POST \
    -H "Authorization: Bearer ${api_key}" \
    -H "Content-Type: application/json" \
    -d '{"model":"auto","messages":[{"role":"user","content":"smoke check"}]}' \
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

check_health "gateway" "$GATEWAY_URL"
check_health "control" "$CONTROL_URL"
check_eval_team_and_completions

echo "All smoke checks passed."
