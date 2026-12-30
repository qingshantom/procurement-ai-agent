"""Lightweight text-only PDF loader reusing DocumentMetadata and DocumentChunk contracts.

Scope (W51 Day 3):
- Extracts selectable text from digital PDFs via `pypdf.PdfReader`.
- Fails fast with a clear error on scanned/image-only PDFs (OCR is out of scope for MVP).
- Emits the exact same immutable `DocumentChunk` model as Markdown documents so PDF chunks
  plug directly into QdrantVectorStore and BM25Retriever.
"""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from procurement_agent.chunker import (
    DEFAULT_MAX_CHARS,
    DocumentChunk,
    DocumentMetadata,
    build_embedding_text,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*")


def _normalize_page_text(raw_text: str) -> str:
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized.splitlines()]
    compact = "\n".join(line for line in lines if line)
    return compact.strip()


def _split_pdf_text(text: str, *, max_chars: int) -> list[str]:
    """Split extracted PDF page text into pieces <= max_chars (sentence-aware fallback)."""
    if len(text) <= max_chars:
        return [text]

    # Expand long single lines (common in pypdf output) along sentence boundaries first.
    units: list[str] = []
    for line in text.splitlines():
        if len(line) <= max_chars:
            units.append(line)
            continue
        sentences = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(line) if seg.strip()]
        for seg in sentences:
            if len(seg) <= max_chars:
                units.append(seg)
            else:
                for start in range(0, len(seg), max_chars):
                    units.append(seg[start : start + max_chars])

    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for unit in units:
        sep = 1 if buf else 0
        if buf and buf_len + sep + len(unit) > max_chars:
            pieces.append("\n".join(buf))
            buf = [unit]
            buf_len = len(unit)
        else:
            buf.append(unit)
            buf_len += sep + len(unit)
    if buf:
        pieces.append("\n".join(buf))
    return pieces


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract non-empty (1-based page_no, cleaned_text) pairs from a text-based PDF."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for page_no, page in enumerate(reader.pages, start=1):
        cleaned = _normalize_page_text(page.extract_text() or "")
        if cleaned:
            pages.append((page_no, cleaned))

    if not pages:
        raise ValueError(
            f"No extractable text found in {pdf_path.name}; "
            "scanned image PDFs require OCR and are not supported."
        )
    return pages


def chunk_pdf_file(
    pdf_path: Path,
    metadata: DocumentMetadata,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[DocumentChunk]:
    """Read a text-based PDF and emit structured DocumentChunk instances per page."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    pages = extract_pdf_pages(pdf_path)
    chunks: list[DocumentChunk] = []

    for page_no, page_text in pages:
        section_path = (f"第 {page_no} 页",)
        clause_id = f"p{page_no}"
        pieces = _split_pdf_text(page_text, max_chars=max_chars)
        for chunk_index, piece in enumerate(pieces):
            chunk_id = f"{metadata.doc_id}::{clause_id}::{chunk_index}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=metadata.doc_id,
                    doc_title=metadata.doc_title,
                    doc_type=metadata.doc_type,
                    status=metadata.status,
                    effective_date=metadata.effective_date,
                    source_file=metadata.source_file,
                    section_path=section_path,
                    clause_id=clause_id,
                    chunk_index=chunk_index,
                    content=piece,
                    embedding_text=build_embedding_text(
                        metadata.doc_title,
                        section_path,
                        piece,
                    ),
                )
            )
    return chunks
