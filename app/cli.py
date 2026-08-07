"""Command-line review runner for CI / GitHub Actions (plan.md §7 Phase 4).

Runs the full multi-agent pipeline against a pull request and posts the results
as inline review comments. Designed to run inside a GitHub Actions workflow
using the job's ``GITHUB_TOKEN``, but also usable locally.

Usage:
    python -m app.cli --repo owner/name --pr 42 [--token <gh_token>]
                      [--fail-on-severity critical] [--dry-run]

Environment fallbacks (as set by GitHub Actions):
    GITHUB_REPOSITORY   -> --repo
    GITHUB_TOKEN        -> --token
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from app.agents.context import ReviewContext
from app.agents.orchestrator import run_review
from app.agents.schemas import Severity
from app.core import config
from app.core.guardrails import scrub_secrets_and_pii
from app.services.github import GitHubClient

logger = logging.getLogger("app.cli")

_SEVERITY_CHOICES = [s.value for s in Severity]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI multi-agent PR review runner.")
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        help="Repository in owner/name form (default: $GITHUB_REPOSITORY).",
    )
    parser.add_argument("--pr", type=int, required=True, help="Pull request number.")
    parser.add_argument(
        "--token",
        default=os.environ.get("GITHUB_TOKEN", ""),
        help="GitHub token (default: $GITHUB_TOKEN). Ignored if a GitHub App is configured.",
    )
    parser.add_argument(
        "--fail-on-severity",
        choices=_SEVERITY_CHOICES,
        default=None,
        help="Exit non-zero if any kept finding is at or above this severity (gates CI).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the review and print findings without posting to GitHub.",
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    if "/" not in args.repo:
        logger.error("Invalid --repo %r; expected owner/name.", args.repo)
        return 2
    owner, name = args.repo.split("/", 1)

    # CI is non-interactive: never pause on the HITL gate here.
    config.settings.hitl_enabled = False

    # Ensure persistence is ready (best-effort; reviews work without it too).
    from app.core.db import init_db
    await init_db()

    client = GitHubClient(token=args.token or None)
    async with client:
        logger.info("Fetching diff for %s/%s#%d", owner, name, args.pr)
        raw_diff = await client.fetch_pr_diff(owner, name, args.pr)
        head_sha = await client.get_pr_head_sha(owner, name, args.pr)

        ctx = ReviewContext(
            pr_id=str(args.pr),
            repo_name=args.repo,
            commit_sha=head_sha,
            diff=scrub_secrets_and_pii(raw_diff),
        )
        result = await run_review(ctx)

        _print_summary(result)

        if args.dry_run:
            logger.info("Dry run: not posting %d findings.", len(result.findings))
        elif result.findings:
            await client.post_review(
                owner, name, args.pr, head_sha, result.findings, summary=result.pr_summary
            )
            logger.info("Posted %d findings to %s#%d", len(result.findings), args.repo, args.pr)
        else:
            logger.info("No findings to post.")

    return _exit_code(result, args.fail_on_severity)


def _print_summary(result) -> None:
    print(f"::group::AI Code Review — {len(result.findings)} finding(s)")
    for f in result.findings:
        # GitHub Actions annotation format (surfaces inline in the run log).
        level = "error" if f.severity.rank >= Severity.HIGH.rank else "warning"
        print(
            f"::{level} file={f.file_path},line={f.line_start}::"
            f"[{f.severity.value}/{f.issue_type.value}] {f.title}"
        )
    print("::endgroup::")


def _exit_code(result, fail_on: str | None) -> int:
    if not fail_on:
        return 0
    threshold = Severity(fail_on).rank
    worst = max((f.severity.rank for f in result.findings), default=-1)
    if worst >= threshold:
        logger.warning("Failing: a finding meets/exceeds severity '%s'.", fail_on)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
