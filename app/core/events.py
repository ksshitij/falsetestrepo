"""Real-time agent event bus for the SSE dashboard (plan.md §4).

An in-process publish/subscribe hub keyed by ``pr_id``. Agent execution emits
lifecycle + token/cost events; the SSE endpoint subscribes and streams them to
the browser. A bounded per-PR history buffer is replayed to late subscribers so
a dashboard opened mid-run (or after it) still reconstructs the full DAG state.

This implementation is single-process (ideal for the serverless/lightweight
footprint of the Antigravity pattern). For a horizontally-scaled deployment,
swap ``EventBus`` for a Redis pub/sub-backed implementation exposing the same
``subscribe``/``publish``/``reset`` interface — no caller changes required.
"""
from __future__ import annotations

import asyncio
import logging
import time
from enum import Enum

from pydantic import BaseModel, Field

from app.core.llm import TokenUsage
from app.core.pricing import estimate_cost

logger = logging.getLogger(__name__)

_HISTORY_LIMIT = 500


class Stage(str, Enum):
    """Nodes in the review DAG, matching the dashboard workflow tracker."""

    WEBHOOK_INGEST = "webhook_ingest"
    TRIAGE = "triage"
    CODE_REVIEWER = "code_reviewer"
    SECURITY = "security"
    SUMMARIZER = "summarizer"
    SYNTHESIZER = "synthesizer"
    APPROVAL = "approval"
    PIPELINE = "pipeline"


class Status(str, Enum):
    """Node status → dashboard color coding (plan.md §4)."""

    PENDING = "pending"          # gray
    RUNNING = "running"          # pulse blue
    COMPLETED = "completed"      # green
    FAILED = "failed"            # red
    SKIPPED = "skipped"          # gray (routing decided to bypass)
    HUMAN_REVIEW = "human_review"  # yellow (HITL checkpoint)
    DONE = "done"                # terminal pipeline marker


class AgentEvent(BaseModel):
    """A single event pushed to subscribed dashboards over SSE."""

    pr_id: str
    stage: Stage
    status: Status
    message: str = ""
    timestamp: float = Field(default_factory=time.time)
    model: str = ""

    # Per-event token accounting.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    # Running totals for the PR (for the dashboard header).
    cumulative_tokens: int = 0
    cumulative_cost_usd: float = 0.0

    terminal: bool = False


class EventBus:
    """In-process pub/sub hub with per-PR history replay."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[AgentEvent]]] = {}
        self._history: dict[str, list[AgentEvent]] = {}

    def reset(self, pr_id: str) -> None:
        """Clear history for a PR at the start of a fresh run."""
        self._history.pop(pr_id, None)

    def publish(self, event: AgentEvent) -> None:
        """Record ``event`` in history and fan it out to live subscribers."""
        history = self._history.setdefault(event.pr_id, [])
        history.append(event)
        if len(history) > _HISTORY_LIMIT:
            del history[: len(history) - _HISTORY_LIMIT]

        for queue in self._subscribers.get(event.pr_id, set()):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:  # pragma: no cover - unbounded queues used
                logger.warning("Dropping event; subscriber queue full for PR %s", event.pr_id)

    def subscribe(self, pr_id: str) -> asyncio.Queue[AgentEvent]:
        """Register a subscriber, pre-loading it with replayed history."""
        queue: asyncio.Queue[AgentEvent] = asyncio.Queue()
        for event in self._history.get(pr_id, []):
            queue.put_nowait(event)
        self._subscribers.setdefault(pr_id, set()).add(queue)
        return queue

    def unsubscribe(self, pr_id: str, queue: asyncio.Queue[AgentEvent]) -> None:
        """Remove a subscriber; drop the PR bucket when the last one leaves."""
        subs = self._subscribers.get(pr_id)
        if not subs:
            return
        subs.discard(queue)
        if not subs:
            self._subscribers.pop(pr_id, None)


# Process-wide singleton used by the orchestrator and the SSE endpoint.
event_bus = EventBus()


class ReviewEmitter:
    """Convenience publisher scoped to a single PR run.

    Tracks cumulative token/cost totals so every event carries the current
    aggregate for the dashboard header, and derives per-event cost from the
    model + token usage via :func:`app.core.pricing.estimate_cost`.
    """

    def __init__(self, pr_id: str, bus: EventBus = event_bus) -> None:
        self._pr_id = pr_id
        self._bus = bus
        self._cumulative_tokens = 0
        self._cumulative_cost = 0.0

    def _emit(
        self,
        stage: Stage,
        status: Status,
        *,
        message: str = "",
        model: str = "",
        usage: TokenUsage | None = None,
        terminal: bool = False,
    ) -> None:
        cost = 0.0
        prompt = completion = total = 0
        if usage is not None:
            prompt, completion, total = (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
            )
            cost = estimate_cost(model, prompt, completion)
            self._cumulative_tokens += total
            self._cumulative_cost = round(self._cumulative_cost + cost, 6)

        self._bus.publish(
            AgentEvent(
                pr_id=self._pr_id,
                stage=stage,
                status=status,
                message=message,
                model=model,
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
                cost_usd=cost,
                cumulative_tokens=self._cumulative_tokens,
                cumulative_cost_usd=self._cumulative_cost,
                terminal=terminal,
            )
        )

    def running(self, stage: Stage, message: str = "") -> None:
        self._emit(stage, Status.RUNNING, message=message)

    def completed(
        self,
        stage: Stage,
        *,
        message: str = "",
        model: str = "",
        usage: TokenUsage | None = None,
    ) -> None:
        self._emit(stage, Status.COMPLETED, message=message, model=model, usage=usage)

    def failed(self, stage: Stage, message: str = "") -> None:
        self._emit(stage, Status.FAILED, message=message)

    def skipped(self, stage: Stage, message: str = "") -> None:
        self._emit(stage, Status.SKIPPED, message=message)

    def human_review(self, stage: Stage, message: str = "") -> None:
        self._emit(stage, Status.HUMAN_REVIEW, message=message)

    def finished(self, message: str = "") -> None:
        """Emit the terminal pipeline event that closes the SSE stream."""
        self._emit(Stage.PIPELINE, Status.DONE, message=message, terminal=True)

    @property
    def totals(self) -> tuple[int, float]:
        """Return ``(cumulative_tokens, cumulative_cost_usd)`` for this run."""
        return self._cumulative_tokens, self._cumulative_cost

    def budget_exceeded(self, budget_usd: float) -> bool:
        """True when cumulative cost has exceeded the configured per-PR budget."""
        return budget_usd > 0 and self._cumulative_cost > budget_usd


__all__ = [
    "Stage",
    "Status",
    "AgentEvent",
    "EventBus",
    "ReviewEmitter",
    "event_bus",
]
