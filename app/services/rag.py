"""Retrieval-Augmented Generation (RAG) context service (plan.md §6).

Wraps the ChromaDB vector store with a lazily-initialized singleton and a
graceful ``retrieve`` used by the orchestrator to inject relevant repository
guidelines into agent prompts. Retrieval never raises into the review path: any
failure (store unavailable, embedding error) degrades to an empty context.

On first use an optional starter set of coding guidelines is seeded so RAG adds
value out of the box; replace or extend these with your repo's real conventions.
"""
from __future__ import annotations

import asyncio
import logging

from app.core.config import settings
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Truncate very large diffs before embedding the retrieval query.
_MAX_QUERY_CHARS = 6000

_DEFAULT_GUIDELINES: list[tuple[str, str]] = [
    ("sql-injection", "Never build SQL by concatenating or interpolating user input. "
                      "Always use parameterized queries / prepared statements."),
    ("secrets", "Never hardcode secrets, credentials, API keys, or tokens in source. "
                "Load them from environment variables or a secrets manager."),
    ("input-validation", "Validate and sanitize all external input at trust boundaries "
                         "before use, especially in auth, DB, and file/network paths."),
    ("error-handling", "Handle errors explicitly; do not swallow exceptions silently. "
                       "Fail closed on security-relevant checks."),
    ("least-privilege", "Enforce least privilege and explicit authorization checks on every "
                        "protected operation; never trust client-supplied role claims."),
    ("tests", "Add unit tests for new data-access methods and security-sensitive logic, "
              "including negative and boundary cases."),
    ("logging", "Do not log secrets or PII. Scrub sensitive values before logging."),
]

_store: VectorStore | None = None
_seed_lock = asyncio.Lock()
_seeded = False


def _get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


async def _ensure_seeded() -> None:
    """Seed default guidelines once if enabled and the collection is empty."""
    global _seeded
    if _seeded or not settings.rag_seed_defaults:
        _seeded = True
        return
    async with _seed_lock:
        if _seeded:
            return
        store = _get_store()
        try:
            if store.count() == 0:
                await store.upsert(
                    ids=[gid for gid, _ in _DEFAULT_GUIDELINES],
                    documents=[text for _, text in _DEFAULT_GUIDELINES],
                    metadatas=[{"source": "default_guidelines"} for _ in _DEFAULT_GUIDELINES],
                )
                logger.info("Seeded %d default coding guidelines.", len(_DEFAULT_GUIDELINES))
        finally:
            _seeded = True


async def retrieve(query_text: str, top_k: int | None = None) -> list[str]:
    """Return up to ``top_k`` guidelines relevant to ``query_text`` (never raises)."""
    if not settings.rag_enabled or not query_text.strip():
        return []
    try:
        await _ensure_seeded()
        store = _get_store()
        return await store.query(query_text[:_MAX_QUERY_CHARS], top_k or settings.rag_top_k)
    except Exception:
        logger.warning("RAG retrieval failed; proceeding without context.", exc_info=True)
        return []


async def ingest(ids: list[str], documents: list[str], metadatas=None) -> int:
    """Upsert repository knowledge documents; returns the new collection size."""
    store = _get_store()
    await store.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return store.count()


async def seed_defaults(force: bool = False) -> int:
    """Explicitly seed the default guideline set; returns the collection size."""
    global _seeded
    if force:
        _seeded = False
    await _ensure_seeded()
    return _get_store().count()


def count() -> int:
    """Return the number of documents currently in the knowledge collection."""
    return _get_store().count()


__all__ = ["retrieve", "ingest", "seed_defaults", "count"]
