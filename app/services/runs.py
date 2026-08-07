"""Persistent review-run bookkeeping.

Records each pipeline execution (start/finish + findings snapshot + token/cost
totals) into the database so the history UI works. Every write is best-effort:
a persistence failure is logged and never blocks the review pipeline.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import desc, select

from app.agents.context import ReviewContext
from app.agents.schemas import SynthesisResult
from app.core.db import get_sessionmaker
from app.models import ReviewRun, utcnow

logger = logging.getLogger(__name__)


def _languages_json(context: ReviewContext) -> str:
    return json.dumps([lang.display for lang in context.languages], default=str)


async def start_run(context: ReviewContext) -> int | None:
    """Create a ``running`` row for ``context``; returns its id (or None)."""
    try:
        maker = get_sessionmaker()
        async with maker() as session:
            run = ReviewRun(
                pr_id=context.pr_id,
                repo_name=context.repo_name,
                commit_sha=context.commit_sha,
                author=context.author,
                title=context.title,
                status="running",
                languages=_languages_json(context),
                created_by=context.created_by,
            )
            session.add(run)
            await session.commit()
            await session.refresh(run)
            return run.id
    except Exception:
        logger.exception("Failed to record start of review run for PR %s", context.pr_id)
        return None


async def finish_run(
    pr_id: str,
    *,
    status: str,
    synthesis: SynthesisResult | None = None,
    totals: tuple[int, float] | None = None,
    languages: list[str] | None = None,
    budget_exceeded: bool = False,
) -> None:
    """Update the latest running row for ``pr_id`` with final state."""
    try:
        maker = get_sessionmaker()
        async with maker() as session:
            stmt = (
                select(ReviewRun)
                .where(ReviewRun.pr_id == pr_id, ReviewRun.status == "running")
                .order_by(desc(ReviewRun.started_at))
                .limit(1)
            )
            run = (await session.execute(stmt)).scalars().first()
            if run is None:
                return

            run.status = status
            run.finished_at = utcnow()
            if synthesis is not None:
                run.summary = synthesis.pr_summary or ""
                run.approval_status = synthesis.approval_status.value
                run.dropped_findings = synthesis.dropped_findings
                run.findings_count = len(synthesis.findings)
                run.findings_json = json.dumps(
                    [f.model_dump(mode="json") for f in synthesis.findings],
                    default=str,
                )
            if totals is not None:
                run.total_tokens = totals[0]
                run.total_cost_usd = round(totals[1], 6)
            if languages is not None:
                run.languages = json.dumps(languages, default=str)
            run.budget_exceeded = bool(budget_exceeded)
            await session.commit()
    except Exception:
        logger.exception("Failed to finalize review run for PR %s", pr_id)


def _run_summary(run: ReviewRun) -> dict[str, Any]:
    """Serializable, dashboard-friendly view of a run row."""
    return {
        "id": run.id,
        "pr_id": run.pr_id,
        "repo_name": run.repo_name,
        "commit_sha": run.commit_sha,
        "author": run.author,
        "title": run.title,
        "status": run.status,
        "approval_status": run.approval_status,
        "findings_count": run.findings_count,
        "dropped_findings": run.dropped_findings,
        "total_tokens": run.total_tokens,
        "total_cost_usd": run.total_cost_usd,
        "budget_exceeded": run.budget_exceeded,
        "languages": _load_json(run.languages, []),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
    }


def _load_json(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except ValueError:
        return default


async def list_runs(
    page: int = 1,
    page_size: int = 20,
    repo_name: str | None = None,
) -> dict[str, Any]:
    """Return a page of review runs (newest first) with a total count."""
    try:
        maker = get_sessionmaker()
        async with maker() as session:
            conds = [ReviewRun.repo_name == repo_name] if repo_name else []
            total = len(
                (await session.execute(select(ReviewRun.id).where(*conds))).scalars().all()
            )
            stmt = (
                select(ReviewRun)
                .where(*conds)
                .order_by(desc(ReviewRun.started_at))
                .offset((max(1, page) - 1) * page_size)
                .limit(page_size)
            )
            rows = (await session.execute(stmt)).scalars().all()
            return {"total": total, "page": page, "page_size": page_size, "runs": [_run_summary(r) for r in rows]}
    except Exception:
        logger.exception("Failed to list review runs")
        return {"total": 0, "page": page, "page_size": page_size, "runs": []}


async def get_run(run_id: int) -> dict[str, Any] | None:
    """Return a single run including its findings snapshot."""
    try:
        maker = get_sessionmaker()
        async with maker() as session:
            run = await session.get(ReviewRun, run_id)
            if run is None:
                return None
            data = _run_summary(run)
            data["summary"] = run.summary
            data["findings"] = _load_json(run.findings_json, [])
            return data
    except Exception:
        logger.exception("Failed to load review run %s", run_id)
        return None


async def get_run_by_pr(pr_id: str) -> dict[str, Any] | None:
    """Return the most recent run for a PR (used to bridge SSE/history)."""
    try:
        maker = get_sessionmaker()
        async with maker() as session:
            stmt = (
                select(ReviewRun)
                .where(ReviewRun.pr_id == pr_id)
                .order_by(desc(ReviewRun.started_at))
                .limit(1)
            )
            run = (await session.execute(stmt)).scalars().first()
            if run is None:
                return None
            data = _run_summary(run)
            data["summary"] = run.summary
            data["findings"] = _load_json(run.findings_json, [])
            return data
    except Exception:
        logger.exception("Failed to load review run for PR %s", pr_id)
        return None


__all__ = ["start_run", "finish_run", "list_runs", "get_run", "get_run_by_pr"]
