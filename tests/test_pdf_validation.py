"""Tests for PDF validation, error handling, OCR rejection, and page-bounded chunking."""

from __future__ import annotations

import pymupdf as fitz
import pytest

from src.pdf_ingest import PDFValidationError, extract_runtime_pdf


def test_rejects_corrupt_and_non_pdf_bytes() -> None:
    with pytest.raises(PDFValidationError, match="signature"):
        extract_runtime_pdf(b"not a pdf at all", filename="bad.pdf")


def test_rejects_password_protected_pdf(make_pdf) -> None:
    raw = make_pdf([["Confidential financial statement"]])
    doc = fitz.open(stream=raw, filetype="pdf")
    encrypted = doc.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    with pytest.raises(PDFValidationError, match="Password-protected|encrypted"):
        extract_runtime_pdf(encrypted, filename="locked.pdf")


def test_rejects_scanned_image_only_pdf_requiring_ocr() -> None:
    doc = fitz.open()
    doc.new_page()  # blank/no text
    raw = doc.tobytes()
    doc.close()

    with pytest.raises(PDFValidationError, match="OCR"):
        extract_runtime_pdf(raw, filename="scanned.pdf")


def test_rejects_pdf_exceeding_500_page_limit() -> None:
    doc = fitz.open()
    for _ in range(501):
        doc.new_page()
    raw = doc.tobytes()
    doc.close()

    with pytest.raises(PDFValidationError, match="500-page"):
        extract_runtime_pdf(raw, filename="huge.pdf")


def test_page_bounded_overlapping_chunking(make_pdf) -> None:
    long_p1 = ["Sentence number " + str(i) + " with financial context." for i in range(90)]
    p2 = ["Page two standalone unique marker ZEBRA99."]
    raw = make_pdf([long_p1, p2])

    res = extract_runtime_pdf(raw, filename="report.pdf", chunk_chars=500, overlap_chars=100)
    assert res.page_count == 2
    p1_chunks = [c for c in res.chunks if c.page_or_row == 1]
    p2_chunks = [c for c in res.chunks if c.page_or_row == 2]
    assert len(p1_chunks) >= 2
    assert len(p2_chunks) == 1
    assert all("ZEBRA99" not in c.text for c in p1_chunks)
    assert "ZEBRA99" in p2_chunks[0].text
