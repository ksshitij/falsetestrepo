"""Langfuse tracing instrumentation.

Provides a single configured Langfuse client and an ``observe_agent`` decorator
that wraps agent execution methods, attaching the run metadata required by the
plan (``pr_id``, ``repo_name``, ``commit_sha``, ``agent_name``) to every trace.

The decorator degrades gracefully: if Langfuse is disabled or unconfigured, the
wrapped function still runs — instrumentation must never break the review path.
"""
from __future__ import annotations

import functools
import logging
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, TypeVar

from app.core.config import settings

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

try:  # Langfuse is optional at import time; absence must not crash the app.
    from langfuse import Langfuse
    from langfuse.decorators import langfuse_context, observe

    _LANGFUSE_IMPORTED = True
except Exception:  # pragma: no cover - exercised only when dep is missing
    Langfuse = None  # type: ignore[assignment,misc]
    langfuse_context = None  # type: ignore[assignment]
    observe = None  # type: ignore[assignment]
    _LANGFUSE_IMPORTED = False


@dataclass(frozen=True)
class TraceMetadata:
    """Metadata tags attached to a Langfuse trace for a single agent run."""

    pr_id: str
    repo_name: str
    commit_sha: str
    agent_name: str
    author: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@functools.lru_cache
def get_langfuse_client() -> "Langfuse | None":
    """Return a cached Langfuse client, or ``None`` when tracing is unavailable."""
    if not (_LANGFUSE_IMPORTED and settings.langfuse_enabled):
        return None
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        logger.warning("Langfuse keys not configured; tracing disabled.")
        return None
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def observe_agent(
    agent_name: str,
) -> Callable[[Callable[..., Awaitable[_T]]], Callable[..., Awaitable[_T]]]:
    """Decorate an async agent method with Langfuse tracing and run metadata.

    The wrapped coroutine may receive a ``metadata: TraceMetadata`` keyword
    argument (or a ``metadata`` positional resolved by the caller); when present
    its fields are promoted to trace tags. Tracing failures are swallowed.
    """

    def decorator(func: Callable[..., Awaitable[_T]]) -> Callable[..., Awaitable[_T]]:
        traced = observe(name=agent_name, as_type="generation")(func) if observe else func

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> _T:
            client = get_langfuse_client()
            metadata = kwargs.get("metadata")

            if client and langfuse_context is not None and isinstance(metadata, TraceMetadata):
                try:
                    langfuse_context.update_current_observation(
                        metadata=metadata.as_dict(),
                    )
                    langfuse_context.update_current_trace(
                        name=f"pr-review::{metadata.pr_id}",
                        metadata=metadata.as_dict(),
                        tags=[agent_name, metadata.repo_name],
                    )
                except Exception:  # pragma: no cover - tracing must never fail the run
                    logger.debug("Langfuse metadata update failed", exc_info=True)

            return await traced(*args, **kwargs)

        return wrapper

    return decorator


def record_generation_usage(usage: Any) -> None:
    """Attach token usage to the active Langfuse generation, if any.

    ``usage`` is a ``TokenUsage`` (or any object exposing ``prompt_tokens`` /
    ``completion_tokens`` / ``total_tokens``). No-ops when tracing is disabled.
    """
    if langfuse_context is None or get_langfuse_client() is None:
        return
    try:
        langfuse_context.update_current_observation(
            usage={
                "input": getattr(usage, "prompt_tokens", 0),
                "output": getattr(usage, "completion_tokens", 0),
                "total": getattr(usage, "total_tokens", 0),
            }
        )
    except Exception:  # pragma: no cover - tracing must never fail the run
        logger.debug("Langfuse usage update failed", exc_info=True)


def flush_traces() -> None:
    """Flush buffered traces (call on shutdown to avoid losing spans)."""
    client = get_langfuse_client()
    if client is not None:
        try:
            client.flush()
        except Exception:  # pragma: no cover
            logger.debug("Langfuse flush failed", exc_info=True)


__all__ = [
    "TraceMetadata",
    "get_langfuse_client",
    "observe_agent",
    "record_generation_usage",
    "flush_traces",
]
