"""Shared per-review context passed between agents."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.core.languages import LanguageInfo
from app.core.observability import TraceMetadata


@dataclass
class ReviewContext:
    """Immutable inputs describing the PR under review, shared by all agents.

    ``diff`` is expected to be *already scrubbed* of secrets/PII by the
    ingestion layer before any agent sees it. ``languages`` is the set of
    languages detected from the diff's file paths; agents use it to anchor
    findings and produce syntax-valid fixes.
    """

    pr_id: str
    repo_name: str
    commit_sha: str
    diff: str
    author: str | None = None
    title: str = ""
    description: str = ""
    rag_context: list[str] = field(default_factory=list)
    languages: list[LanguageInfo] = field(default_factory=list)
    created_by: int | None = None

    def trace_metadata(self, agent_name: str) -> TraceMetadata:
        """Build Langfuse trace metadata scoped to ``agent_name``."""
        return TraceMetadata(
            pr_id=self.pr_id,
            repo_name=self.repo_name,
            commit_sha=self.commit_sha,
            agent_name=agent_name,
            author=self.author,
        )


__all__ = ["ReviewContext"]
