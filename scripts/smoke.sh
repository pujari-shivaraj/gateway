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

check_health "gateway" "$GATEWAY_URL"
check_health "control" "$CONTROL_URL"

echo "All smoke checks passed."
