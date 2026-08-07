"""Multi-agent orchestration pipeline.

Wires the specialized agents into the workflow described in plan.md §2:

    triage ──> (code_reviewer ∥ security) ──> synthesizer

Triage may short-circuit trivial diffs and gates whether the security and
code-review agents run. The code-review and security agents execute
concurrently; the synthesizer then deterministically verifies and merges their
findings. Implemented with plain ``asyncio`` for a lightweight, serverless-
friendly footprint (a drop-in LangGraph ``StateGraph`` can wrap these nodes
later without changing the agent contracts).

Every stage publishes lifecycle + token/cost events through a
:class:`~app.core.events.ReviewEmitter` so the SSE dashboard can render the DAG
illuminating in real time (plan.md §4).
"""
from __future__ import annotations

import asyncio
import logging

from app.agents import code_reviewer, security, summarizer, synthesizer, triage
from app.agents.context import ReviewContext
from app.agents.schemas import AgentReport, ApprovalStatus, SynthesisResult, TriageDecision
from app.core.config import settings
from app.core.events import ReviewEmitter, Stage, event_bus
from app.core.hitl import Decision, review_gate
from app.core.languages import languages_from_diff
from app.core.observability import flush_traces
from app.services import rag, runs

logger = logging.getLogger(__name__)


async def run_review(context: ReviewContext) -> SynthesisResult:
    """Execute the full review pipeline for ``context`` and return the result."""
    event_bus.reset(context.pr_id)
    if not context.languages:
        context.languages = languages_from_diff(context.diff)
    emitter = ReviewEmitter(context.pr_id)
    emitter.completed(
        Stage.WEBHOOK_INGEST,
        message=f"Ingested & scrubbed diff ({len(context.diff)} chars, "
        f"{len(context.languages)} language(s)).",
    )
    await runs.start_run(context)

    try:
        result = await _run(context, emitter)
        await _persist_finish(context, emitter, result)
        return result
    except Exception as exc:  # pipeline-level failure — surface it, then re-raise
        logger.exception("Review pipeline failed for PR %s", context.pr_id)
        emitter.finished(message=f"Pipeline failed: {type(exc).__name__}: {exc}")
        await runs.finish_run(
            context.pr_id,
            status="failed",
            totals=emitter.totals,
            budget_exceeded=emitter.budget_exceeded(settings.pr_cost_budget_usd),
        )
        raise
    finally:
        flush_traces()


async def _persist_finish(
    context: ReviewContext,
    emitter: ReviewEmitter,
    result: SynthesisResult,
) -> None:
    await runs.finish_run(
        context.pr_id,
        status="completed",
        synthesis=result,
        totals=emitter.totals,
        languages=[lang.display for lang in context.languages],
        budget_exceeded=emitter.budget_exceeded(settings.pr_cost_budget_usd),
    )


async def _run(context: ReviewContext, emitter: ReviewEmitter) -> SynthesisResult:
    decision: TriageDecision = await triage.run(
        context,
        metadata=context.trace_metadata(triage.AGENT_NAME),
        emitter=emitter,
    )
    logger.info(
        "Triage complete for PR %s: trivial=%s categories=%s",
        context.pr_id,
        decision.is_trivial,
        [c.value for c in decision.categories],
    )

    if decision.is_trivial:
        # Deterministic early-exit: no LLM review needed for formatting-only diffs.
        emitter.skipped(Stage.CODE_REVIEWER, "Trivial change.")
        emitter.skipped(Stage.SECURITY, "Trivial change.")
        emitter.skipped(Stage.SUMMARIZER, "Trivial change.")
        emitter.skipped(Stage.SYNTHESIZER, "Nothing to synthesize.")
        emitter.skipped(Stage.APPROVAL, "No findings to approve.")
        emitter.finished(message="Trivial change; no review required.")
        return SynthesisResult(findings=[], pr_summary="Trivial change; no review required.")

    # Context retrieval (RAG): inject relevant repo guidelines into agent prompts.
    if settings.rag_enabled:
        context.rag_context = await rag.retrieve(context.diff)
        if context.rag_context:
            logger.info(
                "RAG: injected %d guideline(s) for PR %s",
                len(context.rag_context),
                context.pr_id,
            )

    # Specialized review agents + the PR summarizer run concurrently.
    review_task: asyncio.Task[AgentReport] | None = None
    security_task: asyncio.Task[AgentReport] | None = None
    if decision.requires_code_review:
        review_task = asyncio.create_task(
            code_reviewer.run(
                context,
                metadata=context.trace_metadata(code_reviewer.AGENT_NAME),
                emitter=emitter,
            )
        )
    else:
        emitter.skipped(Stage.CODE_REVIEWER, "Routing skipped code review.")

    if decision.requires_security_review:
        security_task = asyncio.create_task(
            security.run(
                context,
                metadata=context.trace_metadata(security.AGENT_NAME),
                emitter=emitter,
            )
        )
    else:
        emitter.skipped(Stage.SECURITY, "Routing skipped security review.")

    summary_task = asyncio.create_task(
        summarizer.run(
            context,
            metadata=context.trace_metadata(summarizer.AGENT_NAME),
            emitter=emitter,
        )
    )

    pending = [t for t in (review_task, security_task, summary_task) if t is not None]
    await asyncio.gather(*pending, return_exceptions=True)

    reports: list[AgentReport] = []
    for task in (review_task, security_task):
        if task is None:
            continue
        try:
            reports.append(task.result())
        except Exception as exc:  # An agent failure must not sink the whole review.
            logger.error("Agent execution failed: %s", exc, exc_info=exc)

    try:
        pr_summary = summary_task.result() or decision.rationale
    except Exception as exc:
        logger.error("Summarizer failed: %s", exc, exc_info=exc)
        pr_summary = decision.rationale

    emitter.running(Stage.SYNTHESIZER, "Verifying line ranges & fix syntax.")
    synthesis = synthesizer.synthesize(context, reports, pr_summary=pr_summary)
    emitter.completed(
        Stage.SYNTHESIZER,
        message=f"{len(synthesis.findings)} findings kept, {synthesis.dropped_findings} dropped.",
    )

    synthesis = await _apply_approval_gate(context, synthesis, emitter)
    return synthesis


async def _apply_approval_gate(
    context: ReviewContext,
    synthesis: SynthesisResult,
    emitter: ReviewEmitter,
) -> SynthesisResult:
    """Pause for a human decision when a high-risk finding is present (plan.md §4).

    Returns the synthesis with ``findings`` reflecting the decision (kept,
    replaced on override, or cleared on reject/timeout) and an
    ``approval_status`` recording the outcome.
    """
    if not (settings.hitl_enabled and review_gate.requires_approval(synthesis)):
        synthesis.approval_status = ApprovalStatus.AUTO_APPROVED
        emitter.skipped(Stage.APPROVAL, "No high-risk findings; auto-approved.")
        emitter.finished(message=f"Review complete: {len(synthesis.findings)} findings posted.")
        return synthesis

    flagged = sum(1 for f in synthesis.findings if f.severity.value in ("high", "critical"))
    synthesis.approval_status = ApprovalStatus.PENDING
    review_gate.open(context.pr_id, context.repo_name, synthesis)
    emitter.human_review(
        Stage.APPROVAL,
        f"Awaiting lead approval: {flagged} high-risk of {len(synthesis.findings)} findings.",
    )

    try:
        ruling = await review_gate.wait(context.pr_id, timeout=settings.hitl_timeout_seconds)
    except asyncio.TimeoutError:
        synthesis.findings = []
        synthesis.approval_status = ApprovalStatus.TIMED_OUT
        emitter.completed(Stage.APPROVAL, message="Approval timed out — findings held.")
        emitter.finished(message="Review held: approval timed out; nothing posted.")
        return synthesis

    if ruling.decision is Decision.REJECT:
        synthesis.findings = []
        synthesis.approval_status = ApprovalStatus.REJECTED
    elif ruling.decision is Decision.OVERRIDE:
        synthesis.findings = ruling.findings_override or []
        synthesis.approval_status = ApprovalStatus.OVERRIDDEN
    else:  # APPROVE
        synthesis.approval_status = ApprovalStatus.APPROVED
    synthesis.reviewer = ruling.reviewer

    emitter.completed(
        Stage.APPROVAL,
        message=f"{synthesis.approval_status.value} by {ruling.reviewer}"
        + (f" — {ruling.note}" if ruling.note else ""),
    )
    emitter.finished(
        message=f"Review {synthesis.approval_status.value}: "
        f"{len(synthesis.findings)} findings posted."
    )
    return synthesis


__all__ = ["run_review"]
