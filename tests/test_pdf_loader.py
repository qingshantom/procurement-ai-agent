"""Unit tests for lightweight pypdf text extraction and DocumentChunk integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from procurement_agent import pdf_loader
from procurement_agent.bm25_retriever import BM25Retriever
from procurement_agent.chunker import DocumentMetadata
from procurement_agent.pdf_loader import chunk_pdf_file, extract_pdf_pages


def _write_minimal_text_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a real, valid text-bearing PDF using standard Helvetica Type1 font (no binary fixture)."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=595, height=842)
        if not text:
            continue
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
        )
    with path.open("wb") as fp:
        writer.write(fp)


def _sample_metadata(source_file: str = "sample-policy.pdf") -> DocumentMetadata:
    return DocumentMetadata(
        doc_id="POL-PDF-2026",
        doc_title="星辰智造采购补充制度（PDF版）",
        doc_type="policy",
        status="active",
        effective_date="2026-03-01",
        source_file=source_file,
    )


def test_extract_and_chunk_real_generated_pdf_integrates_with_bm25(tmp_path: Path) -> None:
    pdf_path = tmp_path / "rfq-addendum.pdf"
    _write_minimal_text_pdf(
        pdf_path,
        [
            "RFQ-2026-Q4-018 SUP-003 threshold 500k public bidding required.",
            "",  # blank page should be skipped cleanly
            "Contract 3-6-1 payment rule and CFO approval above 30 percent.",
            "Supplier blacklist 3-year ban and annual evaluation rules.",
        ],
    )

    pages = extract_pdf_pages(pdf_path)
    assert len(pages) == 3
    assert pages[0][0] == 1
    assert "SUP-003" in pages[0][1]
    assert pages[1][0] == 3
    assert "3-6-1" in pages[1][1]
    assert pages[2][0] == 4

    chunks = chunk_pdf_file(pdf_path, _sample_metadata(pdf_path.name), max_chars=200)
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "POL-PDF-2026::p1::0"
    assert chunks[0].section_path == ("第 1 页",)
    assert chunks[1].chunk_id == "POL-PDF-2026::p3::0"
    assert chunks[1].embedding_text.startswith("【星辰智造采购补充制度（PDF版） | 第 3 页】")

    # Verify PDF chunks plug straight into BM25Retriever without adaptation.
    retriever = BM25Retriever(chunks)
    hits = retriever.search("SUP-003", top_k=2, status_filter="active")
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "POL-PDF-2026::p1::0"


def test_chunk_pdf_splits_long_chinese_page_by_max_chars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "long-cn.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 stub")

    long_cn_text = (
        "单笔采购金额达到50万元及以上须采用公开招标方式。"
        "供应商预付款超过30%须经财务总监书面特批并提供等额见索即付银行保函。"
        "严禁将同一项目拆分为多笔小额订单规避公开招标门槛或审批权限。"
    )
    fake_reader = SimpleNamespace(
        pages=[SimpleNamespace(extract_text=lambda: long_cn_text)]
    )
    monkeypatch.setattr(pdf_loader, "PdfReader", lambda _: fake_reader)

    chunks = chunk_pdf_file(pdf_path, _sample_metadata(pdf_path.name), max_chars=45)
    assert len(chunks) >= 3
    assert all(len(c.content) <= 45 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].chunk_id == "POL-PDF-2026::p1::0"
    assert chunks[1].chunk_id == "POL-PDF-2026::p1::1"


def test_extract_pdf_fails_fast_on_scanned_empty_or_missing_pdf(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.pdf"
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        extract_pdf_pages(missing)

    blank_pdf = tmp_path / "scanned-empty.pdf"
    _write_minimal_text_pdf(blank_pdf, ["", ""])
    with pytest.raises(ValueError, match="OCR"):
        extract_pdf_pages(blank_pdf)

    with pytest.raises(ValueError, match="max_chars must be positive"):
        chunk_pdf_file(blank_pdf, _sample_metadata(), max_chars=0)
