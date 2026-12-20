"""Persistent ChromaDB collection (cosine space) for policy chunks."""
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

import chromadb

from .chunking import Chunk

logger = logging.getLogger(__name__)
COLLECTION_NAME = "policy_documents"


class VectorStoreError(Exception):
    """ChromaDB initialisation or query problem."""


class VectorStore:
    def __init__(self, persist_dir: str = "chroma_db", collection_name: str = COLLECTION_NAME):
        self.persist_dir = str(Path(persist_dir))
        try:
            self._client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=collection_name, metadata={"hnsw:space": "cosine"})
        except Exception as exc:
            logger.error("ChromaDB init failed: %s", type(exc).__name__)
            raise VectorStoreError(f"Could not initialise ChromaDB at '{persist_dir}'.") from exc

    def total_chunks(self) -> int:
        return self._collection.count()

    def document_chunk_count(self, document_id: str) -> int:
        return len(self._collection.get(where={"document_id": document_id}, include=[])["ids"])

    def has_document(self, document_id: str) -> bool:
        return self.document_chunk_count(document_id) > 0

    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int:
        """Upsert by deterministic chunk_id, so re-ingesting never duplicates rows."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk and embedding counts differ.")
        if not chunks:
            return 0
        try:
            self._collection.upsert(
                ids=[c.chunk_id for c in chunks],
                embeddings=[list(e) for e in embeddings],
                documents=[c.text for c in chunks],
                metadatas=[c.metadata() for c in chunks],
            )
        except Exception as exc:
            raise VectorStoreError("Failed to store chunks in ChromaDB.") from exc
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def query(self, embedding: Sequence[float], document_id: str, k: int = 3) -> List[Dict[str, Any]]:
        """Top-k nearest chunks of ONE document (documents are never mixed)."""
        available = self.document_chunk_count(document_id)
        n = min(k, available)
        if n == 0:
            return []
        try:
            res = self._collection.query(
                query_embeddings=[list(embedding)], n_results=n,
                where={"document_id": document_id},
                include=["documents", "metadatas", "distances"])
        except Exception as exc:
            raise VectorStoreError("ChromaDB query failed.") from exc
        return [{"text": t, "metadata": m, "distance": float(d)}
                for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
