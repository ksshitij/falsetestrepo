"""Approximate per-model cost estimation for the Langfuse metrics panel.

Prices are expressed as ``(input_per_1k, output_per_1k)`` USD per 1,000 tokens.
Gateway pricing is not published, so these are conservative placeholders — tune
them to your negotiated rates. Costs are advisory only and never gate execution.
"""
from __future__ import annotations

# (input_usd_per_1k_tokens, output_usd_per_1k_tokens)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "azure/genailab-maas-gpt-4o-mini": (0.00015, 0.00060),
    "genailab-maas-gpt-5.3-codex": (0.00500, 0.01500),
    "azure_ai/genailab-maas-DeepSeek-R1": (0.00055, 0.00219),
    "gemini-2.5-pro": (0.00125, 0.00500),
    "azure/genailab-maas-text-embedding-3-large": (0.00013, 0.00000),
}

_DEFAULT_PRICING: tuple[float, float] = (0.0, 0.0)


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return the approximate USD cost of a completion for ``model``."""
    input_rate, output_rate = MODEL_PRICING.get(model, _DEFAULT_PRICING)
    cost = (prompt_tokens / 1000.0) * input_rate + (completion_tokens / 1000.0) * output_rate
    return round(cost, 6)


__all__ = ["MODEL_PRICING", "estimate_cost"]
