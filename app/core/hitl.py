"""Human-in-the-Loop (HITL) approval checkpoint (plan.md §4).

When the review surfaces a high-risk finding, the pipeline must pause and wait
for a Lead Reviewer to Approve, Reject, or Override before anything is posted to
GitHub. The pipeline runs in a background task while the decision arrives on a
separate HTTP request, so the two are bridged with an :class:`asyncio.Future`:

* the review coroutine calls :meth:`ReviewGate.open` then ``await``\\s
  :meth:`ReviewGate.wait`;
* the decision endpoint calls :meth:`ReviewGate.resolve`, which completes the
  future and wakes the paused pipeline.

Single-process, in-memory (matches the Antigravity lightweight footprint). For a
scaled deployment, back the pending map + wakeups with Redis and keep this API.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.agents.schemas import ReviewFinding, Severity, SynthesisResult

logger = logging.getLogger(__name__)


class Decision(str, Enum):
    """A lead's ruling at the approval checkpoint."""

    APPROVE = "approve"    # post the findings as-is
    REJECT = "reject"      # discard; post nothing
    OVERRIDE = "override"  # post a lead-edited subset of findings


@dataclass(frozen=True)
class ReviewDecision:
    """The resolved outcome supplied by a reviewer."""

    decision: Decision
    reviewer: str = "unknown"
    note: str = ""
    findings_override: list[ReviewFinding] | None = None


@dataclass
class PendingReview:
    """A review paused at the checkpoint, awaiting a decision."""

    pr_id: str
    repo_name: str
    synthesis: SynthesisResult
    future: "asyncio.Future[ReviewDecision]"
    created_at: float = field(default_factory=time.time)

    def summary(self) -> dict[str, Any]:
        """Serializable view for the pending-review API / dashboard."""
        return {
            "pr_id": self.pr_id,
            "repo_name": self.repo_name,
            "created_at": self.created_at,
            "flagged_count": _count_flagged(self.synthesis.findings),
            "findings": [f.model_dump(mode="json") for f in self.synthesis.findings],
        }


def _count_flagged(findings: list[ReviewFinding]) -> int:
    return sum(1 for f in findings if _is_high_risk(f))


def _is_high_risk(finding: ReviewFinding) -> bool:
    """A finding gates the review if it is CRITICAL, or security ≥ HIGH."""
    if finding.severity.rank >= Severity.CRITICAL.rank:
        return True
    return (
        finding.issue_type.value == "security"
        and finding.severity.rank >= Severity.HIGH.rank
    )


class ReviewGate:
    """Registry of paused reviews plus the approval policy."""

    def __init__(self) -> None:
        self._pending: dict[str, PendingReview] = {}

    @staticmethod
    def requires_approval(synthesis: SynthesisResult) -> bool:
        """True if any finding is high-risk enough to need a human sign-off."""
        return any(_is_high_risk(f) for f in synthesis.findings)

    def open(self, pr_id: str, repo_name: str, synthesis: SynthesisResult) -> None:
        """Register a checkpoint and create the awaitable decision future."""
        loop = asyncio.get_running_loop()
        self._pending[pr_id] = PendingReview(
            pr_id=pr_id,
            repo_name=repo_name,
            synthesis=synthesis,
            future=loop.create_future(),
        )
        logger.info("HITL checkpoint opened for PR %s", pr_id)

    async def wait(self, pr_id: str, timeout: int) -> ReviewDecision:
        """Block until a decision is resolved, or raise ``TimeoutError``.

        ``timeout`` of 0 means wait indefinitely. The pending entry is always
        cleaned up on exit (decision, timeout, or cancellation).
        """
        pending = self._pending.get(pr_id)
        if pending is None:
            raise KeyError(f"No pending review for PR {pr_id}")
        try:
            if timeout and timeout > 0:
                return await asyncio.wait_for(pending.future, timeout=timeout)
            return await pending.future
        finally:
            self._pending.pop(pr_id, None)

    def resolve(self, pr_id: str, decision: ReviewDecision) -> None:
        """Complete a pending review with ``decision`` (called by the API).

        Raises ``KeyError`` if unknown and ``RuntimeError`` if already decided.
        """
        pending = self._pending.get(pr_id)
        if pending is None:
            raise KeyError(f"No pending review for PR {pr_id}")
        if pending.future.done():
            raise RuntimeError(f"Review for PR {pr_id} is already decided")
        pending.future.set_result(decision)
        logger.info("HITL checkpoint for PR %s resolved: %s", pr_id, decision.decision.value)

    def get(self, pr_id: str) -> PendingReview | None:
        return self._pending.get(pr_id)

    def list_pending(self) -> list[dict[str, Any]]:
        return [p.summary() for p in self._pending.values()]


# Process-wide singleton shared by the orchestrator and the decision API.
review_gate = ReviewGate()


__all__ = [
    "Decision",
    "ReviewDecision",
    "PendingReview",
    "ReviewGate",
    "review_gate",
]
