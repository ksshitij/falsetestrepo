"""Async SQLAlchemy/SQLModel persistence setup.

The engine is created lazily so importing the app never touches the database
(or requires the driver) — a review pipeline can still run read-mostly if the
store is unavailable. ``init_db`` is idempotent and called from the FastAPI
lifespan and from the CLI.
"""
from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

from app.core.config import settings

logger = logging.getLogger(__name__)

_engine = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def _resolve_database_url() -> str:
    """Normalize the configured URL so plain SQLite paths work out of the box."""
    url = settings.database_url
    if url.startswith("sqlite:///"):
        url = url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    return url


def _ensure_sqlite_parent(url: str) -> None:
    """Create the parent directory for file-based SQLite databases."""
    prefix = "sqlite+aiosqlite:///"
    if not url.startswith(prefix):
        return
    path = url[len(prefix):]
    if not path or path == ":memory:":
        return
    parent = Path(path).resolve().parent
    if not parent.exists():
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError:  # pragma: no cover - read-only FS etc.
            logger.warning("Could not create DB directory %s", parent)


def get_engine():
    """Return the process-wide async engine (created on first use)."""
    global _engine
    if _engine is None:
        url = _resolve_database_url()
        _ensure_sqlite_parent(url)
        _engine = create_async_engine(url, echo=settings.db_echo, future=True)
    return _engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Return the process-wide async session factory."""
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _sessionmaker


async def get_session():
    """FastAPI dependency yielding an ``AsyncSession`` per request."""
    async with get_sessionmaker()() as session:
        yield session


async def init_db() -> bool:
    """Create all tables. Returns True on success, False on failure.

    Failures are logged and swallowed so an unavailable database never
    prevents the web server (or a review) from starting.
    """
    try:
        import app.models  # noqa: F401 - ensure models are registered
        async with get_engine().begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        logger.info("Database schema ready (%s)", settings.database_url)
        return True
    except Exception:
        logger.exception("Database initialization failed; continuing without persistence.")
        return False


__all__ = ["get_engine", "get_sessionmaker", "get_session", "init_db"]
