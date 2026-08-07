"""Persistent domain models (SQLModel / SQLAlchemy).

Persistence turns the previous in-memory singletons (HITL gate, event bus,
run state) into durable records: users, refresh tokens, and review runs with
their findings. The review pipeline stays functional even when persistence is
unavailable (DB writes are best-effort), so this is a safe additive layer.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    """Naive-UTC timestamp for model defaults and DB comparisons.

    SQLAlchemy's SQLite dialect returns naive datetimes, so model timestamps
    and every comparison must use naive UTC to stay consistent.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(SQLModel, table=True):
    """A dashboard account. Roles: admin | lead_reviewer | developer."""

    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True)
    username: str = Field(index=True, unique=True)
    password_hash: str = Field(default="")
    role: str = Field(default="developer", index=True)
    is_active: bool = Field(default=True)
    created_at: datetime = Field(default_factory=utcnow)
    last_login_at: Optional[datetime] = Field(default=None)


class RefreshToken(SQLModel, table=True):
    """A stored, hash-only copy of a rotating refresh token."""

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(index=True, foreign_key="user.id")
    token_hash: str = Field(index=True, unique=True)
    expires_at: datetime = Field(default_factory=utcnow)
    user_agent: str = Field(default="")
    revoked: bool = Field(default=False)
    created_at: datetime = Field(default_factory=utcnow)


class ReviewRun(SQLModel, table=True):
    """One execution of the review pipeline for a pull request.

    ``findings_json`` holds the final (post-synthesis, post-HITL) findings
    snapshot so the history UI can render without re-running anything.
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    pr_id: str = Field(index=True)
    repo_name: str = Field(index=True)
    commit_sha: str = Field(default="")
    author: Optional[str] = Field(default=None)
    title: str = Field(default="")
    status: str = Field(default="running", index=True)  # running|completed|failed|held
    summary: str = Field(default="")
    approval_status: str = Field(default="auto_approved")
    dropped_findings: int = Field(default=0)
    findings_count: int = Field(default=0)
    total_tokens: int = Field(default=0)
    total_cost_usd: float = Field(default=0.0)
    languages: str = Field(default="[]")  # JSON list of detected languages
    budget_exceeded: bool = Field(default=False)
    findings_json: str = Field(default="[]")
    created_by: Optional[int] = Field(default=None)
    started_at: datetime = Field(default_factory=utcnow, index=True)
    finished_at: Optional[datetime] = Field(default=None)


__all__ = ["User", "RefreshToken", "ReviewRun", "utcnow"]
