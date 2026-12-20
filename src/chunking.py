"""Page-aware, character-based text chunking.

Unit: CHARACTERS (not tokens). Size 500, overlap 100. Chunks never cross a page
boundary, so every chunk keeps exactly one, correct page number.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Union

CHUNK_SIZE = 500      # characters
CHUNK_OVERLAP = 100   # characters


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    chunk_index: int
    document_id: str
    document_name: str
    page_number: int
    text: str

    def metadata(self) -> Dict[str, Union[str, int]]:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
        }


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping character windows, preferring to break at spaces."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    pieces: List[str] = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:  # try not to cut a word in half
            space = text.rfind(" ", start + int(size * 0.6), end)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return pieces


def chunk_pages(pages: Sequence, document_id: str, document_name: str,
                size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """Chunk each page separately. `pages` items need .page_number and .text."""
    chunks: List[Chunk] = []
    index = 0
    for page in pages:
        for piece in split_text(page.text, size, overlap):
            chunks.append(Chunk(
                chunk_id=f"{document_id}_p{page.page_number}_c{index}",
                chunk_index=index,
                document_id=document_id,
                document_name=document_name,
                page_number=page.page_number,
                text=piece,
            ))
            index += 1
    return chunks
