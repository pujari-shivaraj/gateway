"""Editable model pricing (USD per 1M tokens) and quality ranks; used for routing and cost accounting."""

from shared.config import get_settings

MODEL_PRICING: dict[str, dict[str, float | int]] = {
    # Groq models
    "openai/gpt-oss-120b": {"usd_in_per_1m": 0.15, "usd_out_per_1m": 0.60, "quality_rank": 2},
    "openai/gpt-oss-20b": {"usd_in_per_1m": 0.075, "usd_out_per_1m": 0.30, "quality_rank": 4},
    "qwen/qwen3.8-27b": {"usd_in_per_1m": 0.20, "usd_out_per_1m": 0.60, "quality_rank": 3},
    "llama-3.3-70b-versatile": {"usd_in_per_1m": 0.59, "usd_out_per_1m": 0.79, "quality_rank": 2},
    "llama-3.1-8b-instant": {"usd_in_per_1m": 0.05, "usd_out_per_1m": 0.08, "quality_rank": 5},
    # Google Gemini models
    "gemini-3.8-flash": {"usd_in_per_1m": 0.75, "usd_out_per_1m": 3.75, "quality_rank": 1},
    "gemini-3.1-flash-lite": {"usd_in_per_1m": 0.25, "usd_out_per_1m": 1.50, "quality_rank": 3},
    "gemini-3-flash-preview": {"usd_in_per_1m": 0.50, "usd_out_per_1m": 3.00, "quality_rank": 2},
    "gemini-3.5-flash": {"usd_in_per_1m": 0.50, "usd_out_per_1m": 3.00, "quality_rank": 2},
    "gemini-3.5-flash-lite": {"usd_in_per_1m": 0.20, "usd_out_per_1m": 1.00, "quality_rank": 4},
    "gemini-2.5-pro": {"usd_in_per_1m": 1.25, "usd_out_per_1m": 10.00, "quality_rank": 1},
    "gemini-2.5-flash": {"usd_in_per_1m": 0.30, "usd_out_per_1m": 2.50, "quality_rank": 2},
    "gemini-2.5-flash-lite": {"usd_in_per_1m": 0.10, "usd_out_per_1m": 0.40, "quality_rank": 4},
    "gemini-embedding-001": {"usd_in_per_1m": 0.15, "usd_out_per_1m": 0.0, "quality_rank": 1},
    # OpenRouter free models (assigned reference list prices for meaningful ₹ cost accounting)
    "nvidia/nemotron-3.5-lightning:free": {"usd_in_per_1m": 0.10, "usd_out_per_1m": 0.30, "quality_rank": 3},
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": {"usd_in_per_1m": 0.12, "usd_out_per_1m": 0.36, "quality_rank": 4},
    "nvidia/nemotron-3-ultra-550b-a55b:free": {"usd_in_per_1m": 0.40, "usd_out_per_1m": 1.20, "quality_rank": 2},
    "google/gemma-4-31b-it:free": {"usd_in_per_1m": 0.13, "usd_out_per_1m": 0.38, "quality_rank": 3},
    "google/gemma-4-26b-a4b-it:free": {"usd_in_per_1m": 0.10, "usd_out_per_1m": 0.30, "quality_rank": 4},
    "z-ai/glm-5.3:free": {"usd_in_per_1m": 0.20, "usd_out_per_1m": 0.60, "quality_rank": 3},
    "meta-llama/llama-3.3-70b-instruct:free": {"usd_in_per_1m": 0.30, "usd_out_per_1m": 0.90, "quality_rank": 3},
}

DEFAULT_PRICING: dict[str, float | int] = {
    "usd_in_per_1m": 0.25,
    "usd_out_per_1m": 0.75,
    "quality_rank": 5,
}


def get_model_pricing(model_id: str) -> dict[str, float | int]:
    """Return pricing and quality rank for a model ID, falling back to DEFAULT_PRICING."""
    return MODEL_PRICING.get(model_id, DEFAULT_PRICING)


def usd_to_inr(usd: float, usd_inr_rate: float) -> float:
    """Convert a USD amount into INR using the configured exchange rate."""
    return usd * usd_inr_rate


def cost_inr(
    model_id: str,
    tokens_in: int,
    tokens_out: int,
    usd_inr_rate: float | None = None,
) -> float:
    """Compute request cost in INR rounded to 6 decimals using list pricing."""
    rate = usd_inr_rate if usd_inr_rate is not None else get_settings().USD_INR_RATE
    pricing = get_model_pricing(model_id)
    usd_cost = (
        (tokens_in / 1_000_000) * float(pricing["usd_in_per_1m"])
        + (tokens_out / 1_000_000) * float(pricing["usd_out_per_1m"])
    )
    return round(usd_to_inr(usd_cost, rate), 6)


def compute_cost_inr(
    model_id: str,
    tokens_in: int,
    tokens_out: int,
    usd_inr_rate: float,
) -> float:
    """Backward-compatible wrapper returning cost_inr rounded to 6 decimals."""
    return cost_inr(model_id, tokens_in, tokens_out, usd_inr_rate)
