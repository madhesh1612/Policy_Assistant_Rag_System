"""Semantic retrieval: embed the question, return exactly the top-3 chunks."""
from dataclasses import dataclass
from typing import List

TOP_K = 3


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    chunk_id: str
    page_number: int
    text: str
    distance: float          # cosine distance from ChromaDB (lower = closer); not rescaled
    document_id: str = ""
    document_name: str = ""

    @property
    def similarity(self) -> float:
        """Cosine similarity = 1 - cosine distance (a direct transformation, not invented)."""
        return 1.0 - self.distance


class Retriever:
    def __init__(self, embedder, store, top_k: int = TOP_K):
        self.embedder, self.store, self.top_k = embedder, store, top_k

    def retrieve(self, question: str, document_id: str) -> List[RetrievedChunk]:
        rows = self.store.query(self.embedder.embed_query(question), document_id, self.top_k)
        return [RetrievedChunk(
            rank=i + 1,
            chunk_id=r["metadata"]["chunk_id"],
            page_number=int(r["metadata"]["page_number"]),
            text=r["text"], distance=r["distance"],
            document_id=r["metadata"].get("document_id", ""),
            document_name=r["metadata"].get("document_name", ""),
        ) for i, r in enumerate(rows)]
