"""Structured agent I/O contracts.

Every agent produces strongly-typed Pydantic output so downstream stages (the
synthesizer, GitHub formatter, dashboard) can rely on a stable schema. The core
finding shape carries the fields mandated by plan.md §3:
``file_path``, ``line_start``, ``line_end``, ``issue_type``, ``suggested_fix``,
and ``confidence_score``.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class IssueType(str, Enum):
    """Category of a finding, used for routing and dashboard grouping."""

    BUG = "bug"
    SECURITY = "security"
    PERFORMANCE = "performance"
    STYLE = "style"
    MAINTAINABILITY = "maintainability"
    LOGIC = "logic"
    DOCUMENTATION = "documentation"


class Severity(str, Enum):
    """Impact ranking for a finding."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        """Numeric ordering (higher = more severe) for threshold comparisons."""
        return _SEVERITY_ORDER[self]


_SEVERITY_ORDER: dict["Severity", int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class ApprovalStatus(str, Enum):
    """Outcome of the human-in-the-loop approval checkpoint."""

    AUTO_APPROVED = "auto_approved"  # no human gate was required
    PENDING = "pending"              # awaiting a lead's decision
    APPROVED = "approved"            # lead approved as-is
    OVERRIDDEN = "overridden"        # lead approved a modified finding set
    REJECTED = "rejected"            # lead rejected; nothing posted
    TIMED_OUT = "timed_out"          # no decision in time; held, nothing posted


class RiskCategory(str, Enum):
    """Triage classification of the change area (plan.md §2 workflow)."""

    AUTH = "auth"
    DATABASE = "database"
    API = "api"
    UI = "ui"
    INFRA = "infra"
    TESTS = "tests"
    DOCS = "docs"
    DEPENDENCY = "dependency"
    OTHER = "other"


class ReviewFinding(BaseModel):
    """A single, line-anchored review finding — the universal agent output unit."""

    file_path: str = Field(..., description="Repository-relative path of the file.")
    line_start: int = Field(..., ge=1, description="First line of the finding (new side).")
    line_end: int = Field(..., ge=1, description="Last line of the finding (new side).")
    issue_type: IssueType = Field(..., description="Category of the finding.")
    severity: Severity = Field(default=Severity.MEDIUM)
    title: str = Field(..., max_length=140, description="Short human-readable summary.")
    description: str = Field(..., description="Explanation of the issue and its impact.")
    suggested_fix: str | None = Field(
        default=None, description="Concrete replacement code, if a fix is proposed."
    )
    suggestion_language: str = Field(
        default="python", description="Language of ``suggested_fix`` for AST validation."
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Agent confidence in the finding [0,1]."
    )
    agent_name: str = Field(default="", description="Producing agent (populated by orchestrator).")

    @model_validator(mode="after")
    def _validate_line_bounds(self) -> "ReviewFinding":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class TriageDecision(BaseModel):
    """Output of the triage agent: routing plan for a diff."""

    categories: list[RiskCategory] = Field(default_factory=list)
    requires_security_review: bool = Field(default=False)
    requires_code_review: bool = Field(default=True)
    is_trivial: bool = Field(
        default=False,
        description="True for pure formatting / non-logic changes that can skip LLM agents.",
    )
    rationale: str = Field(default="", description="Why this routing was chosen.")
    affected_files: list[str] = Field(default_factory=list)


class AgentReport(BaseModel):
    """A specialized agent's full report over a diff."""

    agent_name: str
    findings: list[ReviewFinding] = Field(default_factory=list)
    summary: str = Field(default="")


class SynthesisResult(BaseModel):
    """Final, verified, de-duplicated output of the synthesizer agent."""

    findings: list[ReviewFinding] = Field(default_factory=list)
    dropped_findings: int = Field(
        default=0, description="Count removed by AST / line-range verification or dedup."
    )
    pr_summary: str = Field(default="")
    approval_status: ApprovalStatus = Field(default=ApprovalStatus.AUTO_APPROVED)
    reviewer: str = Field(default="", description="Identity of the deciding lead, if gated.")


__all__ = [
    "IssueType",
    "Severity",
    "ApprovalStatus",
    "RiskCategory",
    "ReviewFinding",
    "TriageDecision",
    "AgentReport",
    "SynthesisResult",
]
