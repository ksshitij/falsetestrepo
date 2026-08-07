"""Shared execution wrapper for LLM-backed agent stages.

Centralizes the running → completed/failed event emission and token-usage
capture so each agent stays a thin prompt + schema definition. Keeps the
dashboard instrumentation identical across every agent.
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from app.core.events import ReviewEmitter, Stage
from app.core.llm import TokenUsage, structured_completion, text_completion
from app.core.observability import record_generation_usage

_TModel = TypeVar("_TModel", bound=BaseModel)


async def run_llm_stage(
    emitter: ReviewEmitter | None,
    stage: Stage,
    model: str,
    *,
    system_prompt: str,
    user_content: str,
    schema: Type[_TModel],
    temperature: float = 0.0,
) -> _TModel:
    """Execute one LLM stage, emitting lifecycle + usage events around it."""
    if emitter is not None:
        emitter.running(stage, message=f"Invoking {model}")

    captured: dict[str, TokenUsage] = {}

    def _capture(usage: TokenUsage) -> None:
        captured["usage"] = usage
        record_generation_usage(usage)  # attach to the active Langfuse generation

    try:
        result = await structured_completion(
            model=model,
            system_prompt=system_prompt,
            user_content=user_content,
            schema=schema,
            temperature=temperature,
            on_usage=_capture,
        )
    except Exception as exc:  # surface the failure on the dashboard, then propagate
        if emitter is not None:
            emitter.failed(stage, message=f"{type(exc).__name__}: {exc}")
        raise

    if emitter is not None:
        emitter.completed(stage, model=model, usage=captured.get("usage"))
    return result


async def run_text_stage(
    emitter: ReviewEmitter | None,
    stage: Stage,
    model: str,
    *,
    system_prompt: str,
    user_content: str,
    temperature: float = 0.0,
    completed_message: str | None = None,
) -> str:
    """Execute one text-output LLM stage with lifecycle + usage emission."""
    if emitter is not None:
        emitter.running(stage, message=f"Invoking {model}")

    captured: dict[str, TokenUsage] = {}

    def _capture(usage: TokenUsage) -> None:
        captured["usage"] = usage
        record_generation_usage(usage)

    try:
        result = await text_completion(
            model=model,
            system_prompt=system_prompt,
            user_content=user_content,
            temperature=temperature,
            on_usage=_capture,
        )
    except Exception as exc:
        if emitter is not None:
            emitter.failed(stage, message=f"{type(exc).__name__}: {exc}")
        raise

    if emitter is not None:
        emitter.completed(
            stage,
            model=model,
            usage=captured.get("usage"),
            message=completed_message if completed_message is not None else result,
        )
    return result


__all__ = ["run_llm_stage", "run_text_stage"]
