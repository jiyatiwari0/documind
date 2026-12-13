"""Tests for query normalization, FY parsing, two-stage FTS5 retrieval, and diversity guarantees."""

from __future__ import annotations

from src.metadata import extract_fiscal_start_years, infer_reporting_year_from_filename
from src.retrieval import build_fts5_queries, normalize_query_tokens, retrieve_relevant_chunks
from src.storage import ChunkInput, SessionStore


def test_query_normalization_and_year_parsing() -> None:
    tokens = normalize_query_tokens("What were TCS revenues and profits in the annual report?")
    assert "revenue" in tokens
    assert "profit" in tokens
    assert "annual" not in tokens

    assert extract_fiscal_start_years("2024-25 and FY 2023") == [2024, 2022]
    assert infer_reporting_year_from_filename("tcs-ar-26.pdf") == "2025-26"
    assert infer_reporting_year_from_filename("infy-fy25.pdf") == "2024-25"

    and_q, or_q = build_fts5_queries(["revenue", "cloud"])
    assert "AND" in and_q and "OR" in or_q


def test_cross_company_and_multi_year_diversity_guarantees() -> None:
    store = SessionStore()
    # Add 4 TCS chunks vs 1 Infosys chunk to verify Infosys isn't crowded out
    for idx, fy in enumerate(["2022-23", "2023-24", "2024-25"]):
        store.add_document(
            filename=f"tcs-{fy}.pdf",
            source_type="pdf",
            company="TCS",
            scope_key="company:TCS",
            fiscal_year=fy,
            page_count=20,
            row_count=0,
            byte_size=100,
            sha256=f"t-{idx}",
            chunks=[
                ChunkInput(
                    0,
                    1,
                    "Page 1",
                    "text",
                    f"TCS consolidated cloud and GenAI strategy in {fy} drove strong demand.",
                ),
                ChunkInput(
                    1,
                    1,
                    "Page 1",
                    "text",
                    f"TCS cloud revenue expansion in {fy}.",
                ),
                ChunkInput(
                    2,
                    1,
                    "Page 1",
                    "text",
                    f"TCS third chunk same page {fy} should be capped at 2.",
                ),
            ],
        )
    store.add_document(
        filename="infosys-2024-25.pdf",
        source_type="pdf",
        company="Infosys",
        scope_key="company:Infosys",
        fiscal_year="2024-25",
        page_count=20,
        row_count=0,
        byte_size=100,
        sha256="inf-1",
        chunks=[
            ChunkInput(
                0,
                2,
                "Page 2",
                "text",
                "Infosys cloud platform Cobalt accelerated GenAI client transformation in 2024-25.",
            )
        ],
    )

    docs = store.list_documents()
    hits = retrieve_relevant_chunks(
        "Compare TCS and Infosys cloud GenAI strategy in 2022-23 and 2024-25",
        authorized_docs=docs,
        session_store=store,
        top_k=5,
    )
    companies = {h.chunk.company for h in hits}
    assert {"TCS", "Infosys"}.issubset(companies)

    # Max 2 chunks per (doc_id, page_or_row)
    loc_counts: dict[tuple[str, int], int] = {}
    for h in hits:
        k = (h.chunk.global_doc_id, h.chunk.page_or_row)
        loc_counts[k] = loc_counts.get(k, 0) + 1
    assert all(cnt <= 2 for cnt in loc_counts.values())
    store.close()
