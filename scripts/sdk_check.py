"""Live/local SDK verification script using the official openai Python SDK (off the hot path)."""

import argparse
import json
from pathlib import Path
import sys

import httpx
from openai import OpenAI

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.catalog import build_catalog
from shared.config import get_settings

GET_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Mumbai"},
            },
            "required": ["city"],
        },
    },
}


def _mock_get_weather(city: str) -> str:
    return f"29C and sunny in {city}"


def _provision_eval_key(gateway_url: str) -> tuple[str, list[str]]:
    """Create a temporary eval team key and fetch configured real providers."""
    with httpx.Client(timeout=60.0) as http:
        team_resp = http.post(f"{gateway_url}/api/eval/team", json={})
        team_resp.raise_for_status()
        api_key = team_resp.json()["api_key"]

        prov_resp = http.get(f"{gateway_url}/api/eval/providers")
        prov_resp.raise_for_status()
        providers = prov_resp.json()["providers"]
    return api_key, providers


def _first_model_by_provider() -> dict[str, str]:
    """Return the first configured catalog model_id per provider."""
    settings = get_settings()
    first_models: dict[str, str] = {}
    for entry in build_catalog(settings):
        first_models.setdefault(entry.provider, entry.model_id)
    return first_models


def _check_plain(client: OpenAI, model_id: str) -> None:
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": "Reply with one short word: OK"}],
        max_tokens=1024,
    )
    content = (resp.choices[0].message.content or "").strip()
    assert content, "Empty plain completion content"
    assert resp.model == model_id, f"Expected model={model_id}, got {resp.model}"


def _check_stream(client: OpenAI, model_id: str) -> None:
    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": "Count 1 2 3. Reply directly."}],
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=1024,
    )
    ids: set[str] = set()
    parts: list[str] = []
    for chunk in stream:
        if chunk.id:
            ids.add(chunk.id)
        if chunk.model:
            assert chunk.model == model_id, f"Expected chunk.model={model_id}, got {chunk.model}"
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
    assert len(ids) == 1, f"Expected 1 stable id across chunks, got {ids}"
    assert "".join(parts).strip(), "Empty streamed content"


def _check_tool_loop(client: OpenAI, model_id: str) -> None:
    messages: list[dict] = [
        {
            "role": "user",
            "content": "What is the weather in Mumbai? You must call the get_weather tool.",
        }
    ]
    turn1 = client.chat.completions.create(
        model=model_id,
        messages=messages,
        tools=[GET_WEATHER_TOOL],
        tool_choice="auto",
        max_tokens=1024,
    )
    msg1 = turn1.choices[0].message
    assert msg1.tool_calls, f"Model {model_id} did not emit tool_calls"
    tc = msg1.tool_calls[0]
    assert tc.function.name == "get_weather", f"Unexpected tool {tc.function.name}"

    args = json.loads(tc.function.arguments or "{}")
    city = str(args.get("city") or "Mumbai")
    weather_result = _mock_get_weather(city)

    messages.append(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tc.id,
            "content": weather_result,
        }
    )

    turn2 = client.chat.completions.create(
        model=model_id,
        messages=messages,
        tools=[GET_WEATHER_TOOL],
        max_tokens=1024,
    )
    final_text = (turn2.choices[0].message.content or "").strip()
    assert final_text, "Empty 2nd-turn tool response"


def run_sdk_checks(gateway_url: str) -> int:
    """Run plain, stream, and 2-turn tool loop checks across every configured provider."""
    base = gateway_url.rstrip("/")
    api_key, providers = _provision_eval_key(base)
    if not providers:
        print("FAIL: GET /api/eval/providers returned no configured providers")
        return 1

    model_map = _first_model_by_provider()
    client = OpenAI(base_url=f"{base}/v1", api_key=api_key, timeout=60.0)
    failures = 0

    for provider in providers:
        model_id = model_map.get(provider)
        if not model_id:
            print(f"[FAIL] {provider}: no model configured in catalog")
            failures += 1
            continue

        for label, fn in (
            ("plain", _check_plain),
            ("stream", _check_stream),
            ("tool_loop", _check_tool_loop),
        ):
            try:
                fn(client, model_id)
                print(f"[PASS] {provider} ({model_id}) - {label}")
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] {provider} ({model_id}) - {label}: {type(exc).__name__}: {exc}")
                failures += 1

    return 0 if failures == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Tomato gateway with official openai SDK.")
    parser.add_argument("--url", default=get_settings().GATEWAY_URL, help="Gateway base URL")
    args = parser.parse_args()
    raise SystemExit(run_sdk_checks(args.url))


if __name__ == "__main__":
    main()
