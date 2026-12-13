"""Tests for modular table-aware PDF ingestion, diagnostics, and metadata extraction."""

from __future__ import annotations

from src.config import IngestionSettings
from src.pdf_ingest import analyze_page_quality, extract_modular_table_aware_pdf


def test_page_quality_diagnostics_flags_blank_sparse_corruption_and_page_no() -> None:
    blank = analyze_page_quality(1, "")
    assert blank.is_blank and not blank.is_sparse

    sparse = analyze_page_quality(2, "Page 2\nShort note")
    assert sparse.is_sparse
    assert sparse.printed_page_number == "2"

    corrupt = analyze_page_quality(3, "Revenue \ufffd was 100 crore " * 5)
    assert corrupt.has_encoding_corruption
    assert not corrupt.is_sparse


def test_modular_pipeline_extracts_metadata_without_guessing_company(make_pdf) -> None:
    raw = make_pdf(
        [
            [
                "Annual Report 2024-25",
                "Consolidated Financial Results",
                "Revenue from operations stood at Rs 50,000 crore.",
            ]
        ],
        metadata={"title": "Integrated Annual Report", "author": "Finance Team"},
    )
    cfg = IngestionSettings(chunk_tokens=200, chunk_overlap_tokens=40, top_k=8)
    res = extract_modular_table_aware_pdf(raw, filename="unknown_corp_2024-25.pdf", settings=cfg)

    assert res.metadata.title == "Integrated Annual Report"
    assert res.metadata.author == "Finance Team"
    assert res.metadata.fiscal_period == "2024-25"
    assert res.metadata.document_type == "Annual Report"
    assert res.metadata.company == ""  # Never guessed
    assert len(res.chunks) >= 1
