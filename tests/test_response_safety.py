"""Tests for pre-call fiscal check, contradiction guard, future-year guard, citations, and error sanitization."""

from __future__ import annotations

from src.deterministic import CitationSource
from src.response_safety import (
    check_fiscal_availability,
    normalize_citations,
    sanitize_llm_error,
    verify_and_finalize_response,
)
from src.storage import StoredDocument


def _docs() -> list[StoredDocument]:
    return [
        StoredDocument(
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
    ]


def _sources() -> list[CitationSource]:
    return [
        CitationSource("S1", "tcs-2024-25.pdf", "Page 10", "Revenue excerpt"),
        CitationSource("S2", "tcs-2024-25.pdf", "Page 20", "Margin excerpt"),
    ]


def test_pre_call_fiscal_availability_refuses_uncovered_year() -> None:
    refusal = check_fiscal_availability("What was revenue in 2028-29?", _docs())
    assert refusal is not None
    assert "2024-25" in refusal

    assert check_fiscal_availability("What was revenue in 2024-25?", _docs()) is None


def test_rejects_contradictory_fiscal_labels_and_unsupported_future_years() -> None:
    contradictory = verify_and_finalize_response(
        "Revenue in 2025-26 (FY2025) was ₹2,55,000 crore [S1].",
        question="What was TCS revenue?",
        sources=_sources(),
        authorized_docs=_docs(),
    )
    assert contradictory.passed is False
    assert "contradictory" in contradictory.answer.lower()

    future_tbl = verify_and_finalize_response(
        "| Year | Revenue |\n| 2026-27 | 3,00,000 | [S1]",
        question="What was TCS revenue?",
        sources=_sources(),
        authorized_docs=_docs(),
    )
    assert future_tbl.passed is False
    assert "2026-27" in future_tbl.answer

    # Allowed when user explicitly asks for forecasts/guidance
    forecast_ok = verify_and_finalize_response(
        "Management outlook mentions potential growth into 2026-27 [S1].",
        question="What is the revenue forecast or outlook for 2026-27?",
        sources=_sources(),
        authorized_docs=_docs(),
    )
    assert forecast_ok.passed is True


def test_citation_normalization_enforcement_and_source_filtering() -> None:
    assert normalize_citations("Fact 【S1】 and [ s2 ] and bare S1.") == "Fact [S1] and [S2] and bare [S1]."

    # Out-of-range citation rejected
    bad_id = verify_and_finalize_response(
        "Revenue grew by 5% [S9].",
        question="How did revenue grow?",
        sources=_sources(),
        authorized_docs=_docs(),
    )
    assert bad_id.passed is False

    # Non-refusal with zero citations rejected
    no_cite = verify_and_finalize_response(
        "Revenue grew by 5%.",
        question="How did revenue grow?",
        sources=_sources(),
        authorized_docs=_docs(),
    )
    assert no_cite.passed is False

    # Valid response filters sources down to only cited IDs
    valid = verify_and_finalize_response(
        "Operating margin remained strong 【S2】.",
        question="How was operating margin?",
        sources=_sources(),
        authorized_docs=_docs(),
    )
    assert valid.passed is True
    assert [s.source_id for s in valid.sources] == ["S2"]


def test_error_sanitization_redacts_secrets_and_traces() -> None:
    err_429 = RuntimeError("HTTP 429 Too Many Requests with key gsk_secret12345")
    safe_429 = sanitize_llm_error(err_429)
    assert "429" in safe_429
    assert "gsk_secret12345" not in safe_429

    err_timeout = TimeoutError("Read timed out after 30s")
    assert "timed out" in sanitize_llm_error(err_timeout).lower()
