"""Tests for deterministic two-year P&L comparison, CC growth, vertical ranking, and permanent overview."""

from __future__ import annotations

from src.deterministic import run_pre_llm_deterministic_handlers
from src.storage import StoredChunk, StoredDocument


def _perm_doc(doc_id: int, filename: str, fy: str) -> StoredDocument:
    return StoredDocument(
        tier="permanent",
        doc_id=doc_id,
        doc_uid=f"p-{doc_id}",
        filename=filename,
        source_type="pdf",
        company="TCS",
        scope_key="company:TCS",
        fiscal_year=fy,
        page_count=300,
        row_count=0,
        byte_size=1000,
        sha256=f"sha-{doc_id}",
    )


def _chunk(doc_id: int, filename: str, fy: str, page: int, text: str) -> StoredChunk:
    return StoredChunk(
        tier="permanent",
        chunk_id=doc_id * 100 + page,
        doc_id=doc_id,
        filename=filename,
        source_type="pdf",
        company="TCS",
        scope_key="company:TCS",
        fiscal_year=fy,
        chunk_index=0,
        page_or_row=page,
        location_label=f"Page {page}",
        chunk_kind="text",
        text=text,
    )


def test_two_year_pnl_comparison_and_glyph_fallback() -> None:
    d23 = _perm_doc(1, "tcs-2022-23.pdf", "2022-23")
    d24 = _perm_doc(2, "tcs-2023-24.pdf", "2023-24")

    # Older 2022-23 report has glyph corruption (\ufffd); 2023-24 report has clean comparative column!
    c23 = _chunk(
        1,
        "tcs-2022-23.pdf",
        "2022-23",
        10,
        "Consolidated Statement of Profit and Loss (₹ in crore)\n"
        "Year ended March 31, 2023  March 31, 2022\n"
        "Revenue from operations \ufffd 2,25,458",
    )
    c24 = _chunk(
        2,
        "tcs-2023-24.pdf",
        "2023-24",
        12,
        "Consolidated Statement of Profit and Loss (₹ in crore)\n"
        "Year ended March 31, 2024  March 31, 2023\n"
        "Revenue from operations   2,40,893   2,25,458\n"
        "Profit for the year   46,099   42,303",
    )

    res = run_pre_llm_deterministic_handlers(
        "Compare TCS revenue between 2022-23 and 2023-24",
        authorized_docs=[d23, d24],
        authorized_chunks=[c23, c24],
        all_scope_docs=[d23, d24],
    )
    assert res is not None
    assert res.handler_name == "two_year_pnl_comparison"
    assert "2,40,893" in res.answer
    assert "2,25,458" in res.answer
    assert "15,435" in res.answer
    assert "+6.85%" in res.answer
    assert "[S1]" in res.answer


def test_constant_currency_vertical_ranking_and_permanent_overview() -> None:
    d24 = _perm_doc(2, "tcs-2023-24.pdf", "2023-24")
    c_pnl = _chunk(
        2,
        "tcs-2023-24.pdf",
        "2023-24",
        12,
        "Consolidated Statement of Profit and Loss (₹ in crore)\n"
        "Year ended March 31, 2024  March 31, 2023\n"
        "Revenue from operations   2,40,893   2,25,458\n"
        "Profit for the year   46,099   42,303",
    )
    c_cc = _chunk(
        2,
        "tcs-2023-24.pdf",
        "2023-24",
        25,
        "Management Discussion and Analysis\n"
        "In 2023-24, constant currency revenue growth was 3.4% year-on-year.",
    )
    c_vert = _chunk(
        2,
        "tcs-2023-24.pdf",
        "2023-24",
        30,
        "Industry Vertical Revenue Breakdown (₹ crore)\n"
        "Banking, Financial Services and Insurance   76,500\n"
        "Retail   38,200\n"
        "Communications   16,400\n"
        "Manufacturing   20,100\n"
        "Life Sciences and Healthcare   26,300",
    )

    cc_res = run_pre_llm_deterministic_handlers(
        "What was constant currency revenue growth in 2023-24?",
        authorized_docs=[d24],
        authorized_chunks=[c_pnl, c_cc, c_vert],
        all_scope_docs=[d24],
    )
    assert cc_res is not None
    assert "3.4%" in cc_res.answer

    vert_res = run_pre_llm_deterministic_handlers(
        "Which industry vertical had the highest revenue in 2023-24?",
        authorized_docs=[d24],
        authorized_chunks=[c_pnl, c_cc, c_vert],
        all_scope_docs=[d24],
    )
    assert vert_res is not None
    assert "Banking, Financial Services and Insurance" in vert_res.answer

    overview_res = run_pre_llm_deterministic_handlers(
        "What is the annual revenue?",
        authorized_docs=[d24],
        authorized_chunks=[c_pnl],
        all_scope_docs=[d24],
        has_active_session_uploads=False,
    )
    assert overview_res is not None
    assert overview_res.handler_name == "permanent_annual_overview"
    assert "2,40,893" in overview_res.answer
