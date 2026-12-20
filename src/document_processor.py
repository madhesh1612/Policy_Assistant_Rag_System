"""PDF validation and page-by-page text extraction with PyMuPDF."""
import hashlib
import logging
from dataclasses import dataclass, field
from typing import List

try:
    import pymupdf  # modern import name
except ImportError:  # older PyMuPDF versions
    import fitz as pymupdf

logger = logging.getLogger(__name__)

MIN_PAGES, MAX_PAGES = 3, 5          # evaluation-document range
MAX_FILE_BYTES = 20 * 1024 * 1024


class DocumentError(Exception):
    """User-presentable document problem (invalid, empty, unreadable PDF)."""


@dataclass
class PageContent:
    page_number: int   # 1-based, same as the page number a reader sees in the PDF viewer
    text: str
    is_empty: bool


@dataclass
class ExtractedDocument:
    document_id: str
    document_name: str
    pages: List[PageContent]
    total_pages: int
    total_characters: int
    empty_pages: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_pdf(data: bytes, filename: str) -> None:
    if not filename or not filename.lower().endswith(".pdf"):
        raise DocumentError("Invalid file type. Please upload a PDF (.pdf) file.")
    if not data:
        raise DocumentError("The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError("The PDF is larger than the 20 MB limit.")
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise DocumentError("This file is not a valid PDF (missing PDF header).")


def compute_document_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def extract_document(data: bytes, filename: str) -> ExtractedDocument:
    validate_pdf(data, filename)
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.error("Could not open PDF %s: %s", filename, type(exc).__name__)
        raise DocumentError("The PDF could not be opened. It may be corrupted.") from exc

    try:
        if getattr(pdf, "needs_pass", False):
            raise DocumentError("The PDF is password protected and cannot be read.")
        if pdf.page_count == 0:
            raise DocumentError("The PDF has no pages.")
        pages: List[PageContent] = []
        for index in range(pdf.page_count):
            try:
                text = pdf[index].get_text("text") or ""
            except Exception as exc:  # one bad page should not kill ingestion
                logger.warning("Extraction failed on page %d: %s", index + 1, type(exc).__name__)
                text = ""
            pages.append(PageContent(index + 1, text, not text.strip()))
    finally:
        pdf.close()

    empty_pages = [p.page_number for p in pages if p.is_empty]
    total_chars = sum(len(p.text.strip()) for p in pages)
    if total_chars == 0:
        raise DocumentError("No readable text found. The PDF may be scanned images (OCR is not supported).")

    warnings: List[str] = []
    if not MIN_PAGES <= len(pages) <= MAX_PAGES:
        warnings.append(f"Document has {len(pages)} pages; the evaluation expects {MIN_PAGES}-{MAX_PAGES} pages.")
    if empty_pages:
        warnings.append(f"Empty or unreadable pages: {empty_pages}.")

    return ExtractedDocument(compute_document_id(data), filename, pages, len(pages),
                             total_chars, empty_pages, warnings)
