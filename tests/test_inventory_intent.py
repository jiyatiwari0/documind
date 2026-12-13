"""Tests for document-inventory intent detection boundaries and formatting."""

from __future__ import annotations

from src.deterministic import handle_document_inventory, is_document_inventory_question
from src.storage import StoredDocument


def test_inventory_inclusion_and_exclusion_boundaries() -> None:
    assert is_document_inventory_question("List all available annual reports") is True
    assert is_document_inventory_question("How many uploaded documents are there?") is True
    assert is_document_inventory_question("Show uploaded files") is True

    # Analytical questions mentioning 'report' must NOT trigger inventory
    assert is_document_inventory_question(
        "What internal financial controls were described in the 2023-24 annual report?"
    ) is False
    assert is_document_inventory_question(
        "What revenue growth does the annual report show?"
    ) is False
    assert is_document_inventory_question(
        "Summarize the risks mentioned in the uploaded reports"
    ) is False


def test_inventory_distinguishes_pdf_only_vs_all_docs_and_escapes_backticks() -> None:
    docs = [
        StoredDocument(
            tier="permanent",
            doc_id=1,
            doc_uid="p1",
            filename="tcs-2024-25.pdf",
            source_type="pdf",
            company="TCS",
            scope_key="company:TCS",
            fiscal_year="2024-25",
            page_count=320,
            row_count=0,
            byte_size=100,
            sha256="p1",
        ),
        StoredDocument(
            tier="session",
            doc_id=2,
            doc_uid="s1",
            filename="weird`sales.csv",
            source_type="csv",
            company="",
            scope_key="file:s1",
            fiscal_year="",
            page_count=0,
            row_count=50,
            byte_size=100,
            sha256="s1",
        ),
    ]
    pdf_only = handle_document_inventory("List available annual reports", docs)
    assert "tcs-2024-25.pdf" in pdf_only.answer
    assert "weird" not in pdf_only.answer

    all_docs = handle_document_inventory("Show all available documents", docs)
    assert "tcs-2024-25.pdf" in all_docs.answer
    assert "`` weird`sales.csv ``" in all_docs.answer
    assert "50 rows" in all_docs.answer
