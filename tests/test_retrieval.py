import pytest

from src.chunking import chunk_pages
from src.document_processor import DocumentError, extract_document
from src.rag_pipeline import PipelineError, PolicyPipeline
from src.retriever import Retriever
from src.vector_store import VectorStore
from tests.conftest import SAMPLE_PDF, FakeEmbedder, ScriptedLLM


@pytest.fixture
def pdf_bytes():
    return SAMPLE_PDF.read_bytes()


@pytest.fixture
def store(tmp_path):
    return VectorStore(str(tmp_path / "db"))


def test_extraction_preserves_page_numbers(pdf_bytes):
    doc = extract_document(pdf_bytes, "leave_policy.pdf")
    assert doc.total_pages == 4 and [p.page_number for p in doc.pages] == [1, 2, 3, 4]
    assert not doc.warnings


def test_invalid_inputs():
    with pytest.raises(DocumentError):
        extract_document(b"hello", "notes.txt")
    with pytest.raises(DocumentError):
        extract_document(b"", "empty.pdf")
    with pytest.raises(DocumentError):
        extract_document(b"this is not a pdf", "fake.pdf")


def test_page_range_warning():
    import pymupdf
    pdf = pymupdf.open(); pdf.new_page().insert_text((72, 72), "Only one page of text."); data = pdf.tobytes()
    assert any("pages" in w for w in extract_document(data, "one.pdf").warnings)


def test_retrieves_exactly_three_with_correct_pages(store, pdf_bytes):
    emb = FakeEmbedder()
    doc = extract_document(pdf_bytes, "leave_policy.pdf")
    chunks = chunk_pages(doc.pages, doc.document_id, doc.document_name)
    store.add_chunks(chunks, emb.embed_texts([c.text for c in chunks]))
    res = Retriever(emb, store).retrieve("Can unused annual leave be carried forward?", doc.document_id)
    assert len(res) == 3
    assert [r.rank for r in res] == [1, 2, 3]
    assert res[0].distance <= res[1].distance <= res[2].distance
    assert 2 in {r.page_number for r in res}            # carry-forward text lives on page 2
    assert "carried forward" in " ".join(r.text for r in res)


def test_fewer_than_three_chunks_returns_all(store):
    from src.chunking import Chunk
    emb = FakeEmbedder()
    cs = [Chunk("d_p1_c0", 0, "d", "x.pdf", 1, "leave text one"), Chunk("d_p1_c1", 1, "d", "x.pdf", 1, "leave text two")]
    store.add_chunks(cs, emb.embed_texts([c.text for c in cs]))
    assert len(Retriever(emb, store).retrieve("leave", "d")) == 2


def test_documents_are_not_mixed(store):
    from src.chunking import Chunk
    emb = FakeEmbedder()
    a = Chunk("a_p1_c0", 0, "A", "a.pdf", 1, "annual leave twenty days")
    b = Chunk("b_p1_c0", 0, "B", "b.pdf", 1, "annual leave thirty days")
    store.add_chunks([a, b], emb.embed_texts([a.text, b.text]))
    res = Retriever(emb, store).retrieve("annual leave", "A")
    assert [r.document_id for r in res] == ["A"]


def test_duplicate_ingestion_and_reprocess(tmp_path, pdf_bytes):
    pipe = PolicyPipeline(FakeEmbedder(), VectorStore(str(tmp_path / "db")), lambda: ScriptedLLM([]), str(tmp_path / "db"))
    first = pipe.ingest(pdf_bytes, "leave_policy.pdf")
    assert first.total_embeddings_generated == first.total_chunks > 0 and not first.already_indexed
    again = pipe.ingest(pdf_bytes, "leave_policy.pdf")
    assert again.already_indexed and again.total_embeddings_generated == 0
    assert again.total_chunks == first.total_chunks               # no duplicate rows
    redo = pipe.ingest(pdf_bytes, "leave_policy.pdf", reprocess=True)
    assert redo.total_embeddings_generated == first.total_chunks and redo.total_chunks == first.total_chunks


def test_active_document_survives_restart(tmp_path, pdf_bytes):
    db = str(tmp_path / "db")
    PolicyPipeline(FakeEmbedder(), VectorStore(db), lambda: ScriptedLLM([]), db).ingest(pdf_bytes, "leave_policy.pdf")
    reopened = PolicyPipeline(FakeEmbedder(), VectorStore(db), lambda: ScriptedLLM([]), db)
    assert reopened.current and reopened.current.document_name == "leave_policy.pdf"


def test_ask_validation(tmp_path, pdf_bytes):
    db = str(tmp_path / "db")
    pipe = PolicyPipeline(FakeEmbedder(), VectorStore(db), lambda: ScriptedLLM([]), db)
    with pytest.raises(PipelineError):
        pipe.ask("What is the leave policy?")        # no document yet
    pipe.ingest(pdf_bytes, "leave_policy.pdf")
    with pytest.raises(PipelineError):
        pipe.ask("   ")                              # empty question
