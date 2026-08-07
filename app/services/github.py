"""GitHub REST API integration.

Async client (httpx) for the two operations the review pipeline needs:

* fetch a PR's unified diff, and
* post review findings as inline comments (batched into a single review).

Authentication prefers a GitHub App (minting short-lived installation tokens via
:class:`~app.services.github_auth.GitHubAppAuth`) and falls back to a pre-issued
token (e.g. the GitHub Actions ``GITHUB_TOKEN``). The client is read-mostly and
never mutates repository contents — inline comments only — honoring the
read-only tool-execution boundary in plan.md §3.
"""
from __future__ import annotations

import logging
from types import TracebackType
from typing import Any

import httpx

from app.agents.schemas import ReviewFinding
from app.core.config import settings
from app.core.tls import configure_tls
from app.services.github_auth import GitHubAppAuth

logger = logging.getLogger(__name__)

_DIFF_MEDIA_TYPE = "application/vnd.github.v3.diff"
_JSON_MEDIA_TYPE = "application/vnd.github+json"


class GitHubClient:
    """Thin async wrapper over the GitHub REST API for PR review workflows."""

    def __init__(
        self,
        token: str | None = None,
        base_url: str | None = None,
        app_auth: GitHubAppAuth | None = None,
    ) -> None:
        self._base_url = (base_url or settings.github_api_base_url).rstrip("/")
        # Auth precedence: explicit static token > GitHub App > configured token.
        self._static_token = token or (
            settings.github_app_installation_token if not app_auth else None
        )
        self._app_auth = app_auth
        if self._app_auth is None and not self._static_token:
            candidate = GitHubAppAuth()
            if candidate.is_configured:
                self._app_auth = candidate
            else:
                self._static_token = settings.github_app_installation_token

        configure_tls()
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=30.0,
            headers={"X-GitHub-Api-Version": "2022-11-28"},
        )

    async def _auth_headers(self, accept: str) -> dict[str, str]:
        """Build request headers with a fresh Authorization bearer token."""
        if self._app_auth is not None:
            token = await self._app_auth.get_installation_token()
        else:
            token = self._static_token or ""
        return {"Authorization": f"Bearer {token}", "Accept": accept}

    async def __aenter__(self) -> "GitHubClient":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch_pr_diff(self, owner: str, repo: str, pr_number: int) -> str:
        """Return the unified diff for a pull request."""
        resp = await self._client.get(
            f"/repos/{owner}/{repo}/pulls/{pr_number}",
            headers=await self._auth_headers(_DIFF_MEDIA_TYPE),
        )
        resp.raise_for_status()
        return resp.text

    async def get_pr_head_sha(self, owner: str, repo: str, pr_number: int) -> str:
        """Return the head commit SHA of a pull request (needed for review comments)."""
        resp = await self._client.get(
            f"/repos/{owner}/{repo}/pulls/{pr_number}",
            headers=await self._auth_headers(_JSON_MEDIA_TYPE),
        )
        resp.raise_for_status()
        return resp.json()["head"]["sha"]

    async def post_review(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        commit_sha: str,
        findings: list[ReviewFinding],
        summary: str = "",
    ) -> dict[str, Any]:
        """Post ``findings`` as inline comments in a single pull-request review."""
        comments = [self._finding_to_comment(f) for f in findings]
        body = {
            "commit_id": commit_sha,
            "body": summary or "Automated multi-agent review.",
            "event": "COMMENT",
            "comments": comments,
        }
        resp = await self._client.post(
            f"/repos/{owner}/{repo}/pulls/{pr_number}/reviews",
            headers=await self._auth_headers(_JSON_MEDIA_TYPE),
            json=body,
        )
        resp.raise_for_status()
        logger.info("Posted review with %d comments to %s/%s#%d", len(comments), owner, repo, pr_number)
        return resp.json()

    @staticmethod
    def _finding_to_comment(finding: ReviewFinding) -> dict[str, Any]:
        """Render a finding as a GitHub review comment with a suggestion block."""
        lines = [
            f"**[{finding.severity.value.upper()} · {finding.issue_type.value}]** {finding.title}",
            "",
            finding.description,
        ]
        if finding.suggested_fix:
            lines += ["", "```suggestion", finding.suggested_fix, "```"]
        lines += ["", f"_confidence: {finding.confidence_score:.2f} · agent: {finding.agent_name}_"]

        comment: dict[str, Any] = {
            "path": finding.file_path,
            "body": "\n".join(lines),
            "line": finding.line_end,
            "side": "RIGHT",
        }
        if finding.line_end != finding.line_start:
            comment["start_line"] = finding.line_start
            comment["start_side"] = "RIGHT"
        return comment


__all__ = ["GitHubClient"]
