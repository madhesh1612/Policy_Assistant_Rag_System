"""Local embeddings with sentence-transformers/all-MiniLM-L6-v2 (no embedding API)."""
import logging
from typing import List, Sequence

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingError(Exception):
    """Embedding model could not be loaded or used."""


class EmbeddingManager:
    """Lazily loads the model once; the same instance embeds chunks AND questions."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                logger.error("Embedding model load failed: %s", type(exc).__name__)
                raise EmbeddingError(
                    f"Could not load embedding model '{self.model_name}'. Check your internet "
                    "connection for the first download and that sentence-transformers is installed."
                ) from exc
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            vectors = self._load().encode(list(texts), normalize_embeddings=True,
                                          show_progress_bar=False)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Embedding generation failed.") from exc
        return [v.tolist() for v in vectors]

    def embed_query(self, question: str) -> List[float]:
        return self.embed_texts([question])[0]
