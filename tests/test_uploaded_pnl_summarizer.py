"""Tests for uploaded single-company P&L summarizer with split headers, note refs, and conflicts."""

from __future__ import annotations

from src.deterministic import run_pre_llm_deterministic_handlers
from src.storage import StoredChunk, StoredDocument


def _sess_doc(doc_id: int, filename: str, fy: str) -> StoredDocument:
    return StoredDocument(
        tier="session",
        doc_id=doc_id,
        doc_uid=f"s-{doc_id}",
        filename=filename,
        source_type="pdf",
        company="Infosys",
        scope_key="company:Infosys",
        fiscal_year=fy,
        page_count=100,
        row_count=0,
        byte_size=1000,
        sha256=f"sh-{doc_id}",
    )


def _sess_chunk(doc_id: int, filename: str, fy: str, page: int, idx: int, text: str) -> StoredChunk:
    return StoredChunk(
        tier="session",
        chunk_id=doc_id * 100 + idx,
        doc_id=doc_id,
        filename=filename,
        source_type="pdf",
        company="Infosys",
        scope_key="company:Infosys",
        fiscal_year=fy,
        chunk_index=idx,
        page_or_row=page,
        location_label=f"Page {page}",
        chunk_kind="text",
        text=text,
    )


def test_split_multiline_headers_note_refs_and_chunk_reconstruction() -> None:
    doc = _sess_doc(1, "infosys-2024-25.pdf", "2024-25")
    # Split across two overlapping chunks on page 5
    c0 = _sess_chunk(
        1,
        "infosys-2024-25.pdf",
        "2024-25",
        5,
        0,
        "Consolidated Statement of Profit and Loss\n"
        "(in ₹ crore)\n"
        "Year ended March 31,\n"
        "2025   2024\n"
        "Revenue from operations   2.18   1,62,990   1,53,670",
    )
    c1 = _sess_chunk(
        1,
        "infosys-2024-25.pdf",
        "2024-25",
        5,
        1,
        "Revenue from operations   2.18   1,62,990   1,53,670\n"
        "Other income   2.19   3,600   4,711\n"
        "Profit for the year   26,750   26,248",
    )
    res = run_pre_llm_deterministic_handlers(
        "Infosys revenue in 2024-25",
        authorized_docs=[doc],
        authorized_chunks=[c0, c1],
        all_scope_docs=[doc],
        has_active_session_uploads=True,
    )
    assert res is not None
    assert res.handler_name == "uploaded_pnl_summary"
    assert "1,62,990" in res.answer
    assert "2.18" not in res.answer


def test_prefers_own_report_and_omits_conflicting_comparatives() -> None:
    d24 = _sess_doc(1, "infosys-2023-24.pdf", "2023-24")
    d25 = _sess_doc(2, "infosys-2024-25.pdf", "2024-25")

    c24 = _sess_chunk(
        1,
        "infosys-2023-24.pdf",
        "2023-24",
        5,
        0,
        "Consolidated Statement of Profit and Loss (₹ in crore)\n"
        "Year ended March 31, 2024   March 31, 2023\n"
        "Revenue from operations   1,53,670   1,46,767",
    )
    # 2024-25 report has conflicting comparative for 2022-23 if both compared, or own report wins for 2023-24
    c25 = _sess_chunk(
        2,
        "infosys-2024-25.pdf",
        "2024-25",
        5,
        0,
        "Consolidated Statement of Profit and Loss (₹ in crore)\n"
        "Year ended March 31, 2025   March 31, 2024\n"
        "Revenue from operations   1,62,990   1,54,000",
    )
    res = run_pre_llm_deterministic_handlers(
        "Infosys revenue in 2023-24",
        authorized_docs=[d24, d25],
        authorized_chunks=[c24, c25],
        all_scope_docs=[d24, d25],
        has_active_session_uploads=True,
    )
    assert res is not None
    # Own 2023-24 report figure (1,53,670) preferred over 2024-25 comparative
    assert "1,53,670" in res.answer


def test_verifiable_abstention_when_no_consolidated_pnl_crores_found() -> None:
    doc = _sess_doc(1, "infosys-notes-2024-25.pdf", "2024-25")
    c_standalone = _sess_chunk(
        1,
        "infosys-notes-2024-25.pdf",
        "2024-25",
        1,
        0,
        "Standalone Statement of Profit and Loss (in USD million)\n"
        "Revenue from operations 18,000",
    )
    res = run_pre_llm_deterministic_handlers(
        "Infosys revenue in 2024-25",
        authorized_docs=[doc],
        authorized_chunks=[c_standalone],
        all_scope_docs=[doc],
        has_active_session_uploads=True,
    )
    assert res is not None
    assert res.handler_name == "uploaded_pnl_abstention"
    assert "could not verify" in res.answer.lower()
