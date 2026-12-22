"""Model catalog built from configured provider model lists and shared/pricing.py; read on hot-path routing."""

from dataclasses import dataclass

from shared.config import Settings
from shared.pricing import get_model_pricing


@dataclass(frozen=True)
class CatalogEntry:
    """Single routable model entry in the Tomato catalog."""

    provider: str
    model_id: str
    usd_in_per_1m: float
    usd_out_per_1m: float
    quality_rank: int

    def inr_in_per_1m(self, usd_inr_rate: float) -> float:
        """Return input price per 1M tokens in INR."""
        return self.usd_in_per_1m * usd_inr_rate

    def inr_out_per_1m(self, usd_inr_rate: float) -> float:
        """Return output price per 1M tokens in INR."""
        return self.usd_out_per_1m * usd_inr_rate


def _parse_models(raw_models: str) -> list[str]:
    """Split a comma-separated model ID string into clean non-empty IDs."""
    return [item.strip() for item in raw_models.split(",") if item.strip()]


def build_catalog(settings: Settings) -> list[CatalogEntry]:
    """Build the ordered model catalog from GROQ_MODELS, GEMINI_MODELS, and OPENROUTER_MODELS."""
    provider_sources = (
        ("groq", settings.GROQ_MODELS),
        ("gemini", settings.GEMINI_MODELS),
        ("openrouter", settings.OPENROUTER_MODELS),
    )
    entries: list[CatalogEntry] = []
    for provider_name, raw_models in provider_sources:
        for model_id in _parse_models(raw_models):
            pricing = get_model_pricing(model_id)
            entries.append(
                CatalogEntry(
                    provider=provider_name,
                    model_id=model_id,
                    usd_in_per_1m=float(pricing["usd_in_per_1m"]),
                    usd_out_per_1m=float(pricing["usd_out_per_1m"]),
                    quality_rank=int(pricing["quality_rank"]),
                )
            )
    return entries


def find_catalog_entry(catalog: list[CatalogEntry], model_id: str) -> CatalogEntry | None:
    """Return the first CatalogEntry matching model_id exactly, or None."""
    for entry in catalog:
        if entry.model_id == model_id:
            return entry
    return None
