"""Shared async LLM client for the GenAI Lab gateway.

Every agent talks to the same OpenAI-compatible gateway (``https://genailab.tcs.in``)
and selects a model id per the plan's routing table. This module centralizes
client construction, retry-with-backoff for transient failures, and a
``structured_completion`` helper that requests JSON output and validates it
against a Pydantic schema — the Instructor-style "strict output schema"
guardrail from plan.md §3.

When ``MOCK_LLM=true`` every call is served by :mod:`app.core.mock_llm` (a
deterministic offline stand-in), so the pipeline and dashboard run with no key.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Awaitable, Callable, Type, TypeVar

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.core.tls import configure_tls

logger = logging.getLogger(__name__)

_TModel = TypeVar("_TModel", bound=BaseModel)

# Exceptions considered "transient" (network / rate-limit / server error).
_TRANSIENT: tuple[type[BaseException], ...] = (
    httpx.HTTPError,
    httpx.TimeoutException,
    ConnectionError,
    OSError,
)


@dataclass(frozen=True)
class TokenUsage:
    """Token accounting for a single completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_response(cls, usage: Any) -> "TokenUsage":
        """Build usage from an OpenAI-style ``response.usage`` (or ``None``)."""
        if usage is None:
            return cls()
        return cls(
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )


def _is_mock() -> bool:
    return bool(settings.mock_llm)


def _supports_custom_temperature(model: str) -> bool:
    """Whether ``model`` accepts a non-default ``temperature``.

    GPT-5 family models (incl. ``gpt-5-codex``) only support ``temperature=1``
    and 400 on anything else, so we omit the parameter for them and let the
    gateway apply its default.
    """
    return "gpt-5" not in model.lower()


def _supports_json_response_format(model: str) -> bool:
    """Whether ``model`` accepts ``response_format={"type": "json_object"}``.

    The codex models route through Azure's Responses API on this gateway, where
    the json_object format is rejected (400 "must contain the word 'json'")
    regardless of message content. For those we omit ``response_format`` and
    rely on the prompt's JSON instruction plus salvage parsing.
    """
    return "codex" not in model.lower()


@lru_cache
def get_llm_client() -> AsyncOpenAI:
    """Return a cached async OpenAI-compatible client bound to the gateway.

    Ensures TLS trust is configured (OS store / CA bundle) so the client works
    behind corporate SSL inspection. When ``llm_verify_ssl`` is explicitly
    disabled an unverified transport is used (development only — insecure).
    """
    configure_tls()
    http_client: httpx.AsyncClient | None = None
    if not settings.llm_verify_ssl:
        logger.warning("LLM TLS verification DISABLED (llm_verify_ssl=false) — insecure.")
        http_client = httpx.AsyncClient(verify=False, timeout=settings.llm_request_timeout)

    return AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "not-set",
        timeout=settings.llm_request_timeout,
        max_retries=settings.llm_max_retries,
        http_client=http_client,
    )


async def _run_with_retry(factory: Callable[[], Awaitable[_TModel]]) -> _TModel:
    """Execute ``factory`` with exponential backoff on transient failures."""
    attempts = max(1, settings.llm_max_retries + 1)
    delay = settings.llm_retry_base_delay
    last_exc: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await factory()
        except BaseException as exc:  # noqa: BLE001 - retry broadly, re-raise last
            if isinstance(exc, asyncio.CancelledError):
                raise
            last_exc = exc
            status = getattr(exc, "status_code", None)
            transient = isinstance(exc, _TRANSIENT) or (status is not None and status in {408, 425, 429, 500, 502, 503, 504})
            if not transient and not isinstance(exc, ValidationError):
                raise
            if attempt < attempts:
                jitter = 0.1 * attempt
                wait = delay * (2 ** (attempt - 1)) + jitter
                logger.warning(
                    "LLM call attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt, attempts, type(exc).__name__, wait,
                )
                await asyncio.sleep(wait)
    assert last_exc is not None
    raise last_exc


async def structured_completion(
    *,
    model: str,
    system_prompt: str,
    user_content: str,
    schema: Type[_TModel],
    temperature: float = 0.0,
    on_usage: Callable[[TokenUsage], None] | None = None,
) -> _TModel:
    """Run a chat completion and parse the response into ``schema``.

    Enforces JSON output via ``response_format`` and validates the payload
    against the supplied Pydantic model, raising ``ValidationError`` if the
    model returns a structurally invalid object. When ``on_usage`` is provided
    it is invoked with the completion's token accounting (for live metrics).
    """
    if _is_mock():
        from app.core import mock_llm

        result = mock_llm.mock_structured(model, schema, user_content)
        if on_usage is not None:
            on_usage(mock_llm.mock_usage(
                len(system_prompt) + len(user_content),
                len(result.model_dump_json()),
            ))
        return result

    client = get_llm_client()
    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    # Only send params the specific model actually supports (see helpers).
    if _supports_custom_temperature(model):
        create_kwargs["temperature"] = temperature
    if _supports_json_response_format(model):
        create_kwargs["response_format"] = {"type": "json_object"}

    async def _call() -> Any:
        response = await client.chat.completions.create(**create_kwargs)
        if on_usage is not None:
            on_usage(TokenUsage.from_response(getattr(response, "usage", None)))
        return response.choices[0].message.content or "{}"

    raw = await _run_with_retry(_call)
    try:
        return schema.model_validate_json(raw)
    except ValidationError:
        # One salvage attempt: the gateway may wrap JSON in prose or code fences.
        payload = _extract_json_object(raw)
        return schema.model_validate(payload)


async def text_completion(
    *,
    model: str,
    system_prompt: str,
    user_content: str,
    temperature: float = 0.0,
    on_usage: Callable[[TokenUsage], None] | None = None,
) -> str:
    """Run a chat completion and return the raw text (no schema/JSON coercion).

    Used by agents whose output is prose (e.g. the PR summarizer) rather than a
    structured object.
    """
    if _is_mock():
        from app.core import mock_llm
        from app.core.languages import languages_from_diff

        result = mock_llm.mock_summary(
            user_content,
            [lang.display for lang in languages_from_diff(user_content)],
        )
        if on_usage is not None:
            on_usage(mock_llm.mock_usage(
                len(system_prompt) + len(user_content), len(result),
            ))
        return result

    client = get_llm_client()
    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if _supports_custom_temperature(model):
        create_kwargs["temperature"] = temperature

    async def _call() -> str:
        response = await client.chat.completions.create(**create_kwargs)
        if on_usage is not None:
            on_usage(TokenUsage.from_response(getattr(response, "usage", None)))
        return response.choices[0].message.content or ""

    return await _run_with_retry(_call)


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed ``texts`` with the configured embedding model."""
    if _is_mock():
        from app.core import mock_llm

        return mock_llm.mock_embed(texts, settings.embedding_dimensions)

    client = get_llm_client()

    async def _call() -> Any:
        return await client.embeddings.create(
            model=settings.model_embedding,
            input=texts,
            dimensions=settings.embedding_dimensions,
        )

    response = await _run_with_retry(_call)
    return [item.embedding for item in response.data]


def _extract_json_object(raw: str) -> dict:
    """Best-effort extraction of the first JSON object embedded in ``raw``."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in model response.")
    return json.loads(raw[start : end + 1])


__all__ = [
    "TokenUsage",
    "get_llm_client",
    "structured_completion",
    "text_completion",
    "embed_texts",
]
