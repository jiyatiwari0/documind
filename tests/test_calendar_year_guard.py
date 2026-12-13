"""Tests for calendar-year vs fiscal-year deterministic guard."""

from __future__ import annotations

from src.deterministic import handle_calendar_year_guard
from src.storage import StoredDocument


def _pdf_doc() -> StoredDocument:
    return StoredDocument(
        tier="permanent",
        doc_id=1,
        doc_uid="p1",
        filename="tcs-2024-25.pdf",
        source_type="pdf",
        company="TCS",
        scope_key="company:TCS",
        fiscal_year="2024-25",
        page_count=300,
        row_count=0,
        byte_size=100,
        sha256="p1",
    )


def _csv_doc() -> StoredDocument:
    return StoredDocument(
        tier="session",
        doc_id=2,
        doc_uid="s1",
        filename="monthly_revenue.csv",
        source_type="csv",
        company="",
        scope_key="file:s1",
        fiscal_year="",
        page_count=0,
        row_count=24,
        byte_size=100,
        sha256="s1",
    )


def test_declines_calendar_year_when_only_pdfs_selected() -> None:
    res = handle_calendar_year_guard(
        "What was TCS revenue for calendar year 2024?",
        [_pdf_doc()],
    )
    assert res is not None
    assert "March 31" in res.answer


def test_allows_calendar_year_when_uploaded_csv_is_present() -> None:
    res = handle_calendar_year_guard(
        "What was revenue for calendar year 2024?",
        [_pdf_doc(), _csv_doc()],
    )
    assert res is None
