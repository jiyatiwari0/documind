"""Tests for company isolation, sidebar locks, compare mode, and per-file scopes."""

from __future__ import annotations

from src.metadata import infer_company_and_scope
from src.routing import route_query
from src.storage import StoredDocument


def _doc(doc_id: int, filename: str, company: str, scope_key: str) -> StoredDocument:
    return StoredDocument(
        tier="session",
        doc_id=doc_id,
        doc_uid=f"session-{doc_id}",
        filename=filename,
        source_type="pdf",
        company=company,
        scope_key=scope_key,
        fiscal_year="2024-25",
        page_count=10,
        row_count=0,
        byte_size=100,
        sha256=f"h{doc_id}",
    )


def test_unknown_uploads_get_isolated_per_file_scopes() -> None:
    comp_a, sk_a = infer_company_and_scope("acme_q4.pdf", tier="session", doc_uid_hint="aaa111")
    comp_b, sk_b = infer_company_and_scope("globex_q4.pdf", tier="session", doc_uid_hint="bbb222")
    assert comp_a == "" and sk_a == "file:aaa111"
    assert comp_b == "" and sk_b == "file:bbb222"


def test_sidebar_lock_blocks_mismatched_company() -> None:
    docs = [
        _doc(1, "tcs-2024-25.pdf", "TCS", "company:TCS"),
        _doc(2, "infosys-2024-25.pdf", "Infosys", "company:Infosys"),
    ]
    res = route_query(
        "What was Infosys revenue in 2024-25?",
        docs_in_scope=docs,
        sidebar_selection="company:TCS",
    )
    assert res.needs_clarification is True
    assert res.sidebar_mismatch is True
    assert res.authorized_docs == []


def test_compare_mode_and_uncompared_multi_company_guard() -> None:
    docs = [
        _doc(1, "tcs-2024-25.pdf", "TCS", "company:TCS"),
        _doc(2, "infosys-2024-25.pdf", "Infosys", "company:Infosys"),
        _doc(3, "wipro-2024-25.pdf", "Wipro", "company:Wipro"),
    ]
    cmp_res = route_query(
        "Compare TCS and Infosys revenue in 2024-25",
        docs_in_scope=docs,
    )
    assert cmp_res.is_compare_mode is True
    assert {d.company for d in cmp_res.authorized_docs} == {"TCS", "Infosys"}

    # Multiple named companies without comparison intent asks for clarification
    ambig = route_query("TCS Infosys revenue 2024-25", docs_in_scope=docs)
    assert ambig.needs_clarification is True
    assert ambig.save_pending_question == "TCS Infosys revenue 2024-25"
