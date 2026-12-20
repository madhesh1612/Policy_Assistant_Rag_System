from types import SimpleNamespace

import pytest

from src.chunking import CHUNK_OVERLAP, CHUNK_SIZE, chunk_pages, split_text


def test_split_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    parts = split_text(text)
    assert len(parts) > 1
    assert all(len(p) <= CHUNK_SIZE for p in parts)
    # consecutive chunks share some text (overlap)
    assert parts[0][-30:].split()[-1] in parts[1]


def test_short_and_empty_text():
    assert split_text("   ") == []
    assert split_text("short text") == ["short text"]


def test_invalid_parameters():
    with pytest.raises(ValueError):
        split_text("abc", size=100, overlap=100)


def test_chunks_never_cross_pages_and_keep_metadata():
    pages = [SimpleNamespace(page_number=1, text="Alpha " * 200), SimpleNamespace(page_number=2, text="Beta " * 200)]
    chunks = chunk_pages(pages, "docid", "policy.pdf")
    assert {c.page_number for c in chunks} == {1, 2}
    for c in chunks:
        assert ("Alpha" in c.text) == (c.page_number == 1)
        assert ("Beta" in c.text) == (c.page_number == 2)
        m = c.metadata()
        assert m["document_id"] == "docid" and m["document_name"] == "policy.pdf"
        assert m["chunk_id"] == c.chunk_id and m["chunk_index"] == c.chunk_index
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
