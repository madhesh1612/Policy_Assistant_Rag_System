"""End-to-end pipeline: ingest PDF -> chunk -> embed -> ChromaDB; ask -> retrieve -> 2 agents."""
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from .agent_orchestrator import OrchestrationResult, abstain_result, run_revision_loop
from .answerer_agent import AnswererAgent
from .checker_agent import CheckerAgent
from .chunking import chunk_pages
from .document_processor import extract_document
from .retriever import Retriever

logger = logging.getLogger(__name__)
MAX_QUESTION_CHARS = 1000


class PipelineError(Exception):
    """User-presentable pipeline problem."""


@dataclass
class IngestionSummary:
    document_id: str
    document_name: str
    total_pages: int
    total_characters: int
    total_chunks: int
    total_embeddings_generated: int
    status: str
    already_indexed: bool = False
    warnings: List[str] = field(default_factory=list)


def evidence_sufficient(chunks) -> bool:
    """Minimal gate: something non-empty was retrieved. Similarity is NOT proof of an answer;
    real sufficiency is decided by the Answerer's can_answer flag and confirmed by the Checker."""
    return any(c.text.strip() for c in chunks)


class PolicyPipeline:
    def __init__(self, embedder, store, llm_factory: Callable, state_dir: str = "chroma_db",
                 top_k: int = 3, max_revisions: int = 2):
        self.embedder, self.store, self.llm_factory = embedder, store, llm_factory
        self.retriever = Retriever(embedder, store, top_k)
        self.max_revisions = max_revisions
        self._state_file = Path(state_dir) / "active_document.json"
        self._agents = None
        self.current: Optional[IngestionSummary] = self._load_active()

    # ---- ingestion -------------------------------------------------------
    def ingest(self, data: bytes, filename: str, reprocess: bool = False) -> IngestionSummary:
        doc = extract_document(data, filename)               # raises DocumentError
        chunks = chunk_pages(doc.pages, doc.document_id, doc.document_name)
        if not chunks:
            raise PipelineError("No text chunks could be created from this document.")
        existing = self.store.document_chunk_count(doc.document_id)
        generated = 0
        if existing and not reprocess:
            status, already = f"Already indexed ({existing} chunks reused, no new embeddings)", True
        else:
            if existing:
                self.store.delete_document(doc.document_id)
            vectors = self.embedder.embed_texts([c.text for c in chunks])
            self.store.add_chunks(chunks, vectors)
            generated, already = len(vectors), False
            status = f"Stored {len(chunks)} chunks in ChromaDB"
        summary = IngestionSummary(doc.document_id, doc.document_name, doc.total_pages, doc.total_characters,
                                   self.store.document_chunk_count(doc.document_id), generated, status,
                                   already, doc.warnings)
        self.current = summary
        self._save_active()
        return summary

    def reset_document(self) -> None:
        if self.current:
            self.store.delete_document(self.current.document_id)
        self.current = None
        if self._state_file.exists():
            self._state_file.unlink()

    # ---- question answering ---------------------------------------------
    def _get_agents(self):
        if self._agents is None:
            llm = self.llm_factory()                         # may raise MissingAPIKeyError
            self._agents = (AnswererAgent(llm), CheckerAgent(llm))
        return self._agents

    def ask(self, question: str) -> OrchestrationResult:
        question = (question or "").strip()
        if not question:
            raise PipelineError("Please enter a question.")
        if len(question) > MAX_QUESTION_CHARS:
            raise PipelineError(f"Question is too long (max {MAX_QUESTION_CHARS} characters).")
        if not self.current:
            raise PipelineError("Upload a policy document first.")
        chunks = self.retriever.retrieve(question, self.current.document_id)
        if not evidence_sufficient(chunks):
            return abstain_result(question, chunks, "No relevant text was retrieved from the document.")
        answerer, checker = self._get_agents()
        return run_revision_loop(question, chunks, answerer, checker, self.max_revisions)

    # ---- persistence of the active document ------------------------------
    def _save_active(self) -> None:
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            self._state_file.write_text(json.dumps(asdict(self.current)), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not save active-document state: %s", exc)

    def _load_active(self) -> Optional[IngestionSummary]:
        try:
            if self._state_file.exists():
                summary = IngestionSummary(**json.loads(self._state_file.read_text(encoding="utf-8")))
                if self.store.has_document(summary.document_id):
                    return summary
        except Exception as exc:
            logger.warning("Ignoring unreadable active-document state: %s", type(exc).__name__)
        return None
