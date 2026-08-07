"""Synthesizer & verification agent.

The reflection loop from plan.md §2/§3. This stage is intentionally
*deterministic* — it does not call an LLM. It merges findings from every
specialized agent and enforces the hallucination guardrails:

1. **Line-range verification** — the finding's ``[line_start, line_end]`` must
   overlap a hunk that the diff actually changed.
2. **AST syntax verification** — any ``suggested_fix`` must parse cleanly for
   its language before it can be posted to a PR.
3. **De-duplication** — findings from different agents pointing at the same
   file/line/issue are collapsed, keeping the highest-confidence one.
"""
from __future__ import annotations

from app.agents.context import ReviewContext
from app.agents.schemas import AgentReport, ReviewFinding, SynthesisResult
from app.core.guardrails import line_range_exists, verify_ast_syntax


def _dedup_key(finding: ReviewFinding) -> tuple[str, int, int, str]:
    return (
        finding.file_path,
        finding.line_start,
        finding.line_end,
        finding.issue_type.value,
    )


def synthesize(
    context: ReviewContext,
    reports: list[AgentReport],
    *,
    pr_summary: str = "",
) -> SynthesisResult:
    """Verify, de-duplicate, and merge agent ``reports`` into a final result."""
    verified: dict[tuple[str, int, int, str], ReviewFinding] = {}
    dropped = 0

    for report in reports:
        for finding in report.findings:
            # Guardrail 1: the target line range must exist in the diff.
            if not line_range_exists(context.diff, finding.line_start, finding.line_end):
                dropped += 1
                continue

            # Guardrail 2: a proposed fix must be syntactically valid.
            if finding.suggested_fix is not None:
                if not verify_ast_syntax(finding.suggested_fix, finding.suggestion_language):
                    # Drop the unsafe fix but keep the finding as advisory-only.
                    finding.suggested_fix = None

            # Guardrail 3: collapse duplicates, keeping the most confident.
            key = _dedup_key(finding)
            existing = verified.get(key)
            if existing is None or finding.confidence_score > existing.confidence_score:
                verified[key] = finding
            else:
                dropped += 1

    merged = sorted(
        verified.values(),
        key=lambda f: (f.severity.value, -f.confidence_score),
    )
    return SynthesisResult(
        findings=merged,
        dropped_findings=dropped,
        pr_summary=pr_summary,
    )


__all__ = ["synthesize"]
