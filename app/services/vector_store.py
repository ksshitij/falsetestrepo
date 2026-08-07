"""ChromaDB vector store for the RAG pipeline.

Stores and retrieves repository knowledge — coding guidelines, architecture
rules, and historical bug fixes — embedded with the gateway's
``text-embedding-3-large`` model (3072-dim). The triage/code-review agents pull
top-k relevant chunks to inject as ``rag_context``.

Embeddings are produced through the shared LLM gateway (``app.core.llm``) rather
than Chroma's default embedder so the whole system uses one model catalog.
"""
from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings

from app.core.config import settings
from app.core.llm import embed_texts

logger = logging.getLogger(__name__)


class VectorStore:
    """Async-friendly wrapper over a ChromaDB collection of repo knowledge."""

    def __init__(self, collection_name: str | None = None) -> None:
        self._collection_name = collection_name or settings.chroma_collection
        self._client = self._build_client()
        self._collection: Collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _build_client(self) -> chromadb.ClientAPI:
        """Connect to a remote Chroma server if configured, else persist locally."""
        if settings.chroma_host:
            return chromadb.HttpClient(
                host=settings.chroma_host,
                port=settings.chroma_port,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    async def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Embed and upsert ``documents`` into the collection under ``ids``."""
        if not documents:
            return
        embeddings = await embed_texts(documents)
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info("Upserted %d documents into '%s'", len(ids), self._collection_name)

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self._collection.count()

    async def query(self, text: str, top_k: int = 5) -> list[str]:
        """Return the ``top_k`` most semantically similar documents to ``text``."""
        if not text.strip():
            return []
        query_embedding = (await embed_texts([text]))[0]
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        documents = result.get("documents") or [[]]
        return documents[0]


__all__ = ["VectorStore"]
