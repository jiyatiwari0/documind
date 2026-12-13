"""End-to-end offline tests for the full QA pipeline with mocked LLM responses."""

from __future__ import annotations

from tests.conftest import MockLLMClient

from src.pdf_ingest import extract_runtime_pdf
from src.pipeline import answer_question
from src.storage import SessionStore


def test_pipeline_end_to_end_with_mocked_llm_and_history_gating(make_pdf) -> None:
    store = SessionStore()
    pdf_bytes = make_pdf(
        [
            [
                "Infosys Limited Annual Report 2024-25",
                "Client Priorities and AI Strategy",
                "Clients focused heavily on cost optimization, cloud migration, and GenAI automation in 2024-25.",
            ]
        ]
    )
    extracted = extract_runtime_pdf(pdf_bytes, filename="infosys-2024-25.pdf")
    store.add_document(
        filename="infosys-2024-25.pdf",
        source_type="pdf",
        company="Infosys",
        scope_key="company:Infosys",
        fiscal_year="2024-25",
        page_count=extracted.page_count,
        row_count=0,
        byte_size=len(pdf_bytes),
        sha256="infy-e2e",
        chunks=extracted.chunks,
    )

    mock_llm = MockLLMClient(
        "Clients prioritized cost optimization and GenAI automation in 2024-25 [S1]."
    )

    # Standalone question must NOT forward chat history to LLM
    res_standalone = answer_question(
        "What priorities did Infosys clients focus on in 2024-25?",
        permanent_store=None,
        session_store=store,
        chat_messages=[{"role": "user", "content": "Prior unrelated turn"}],
        llm_client=mock_llm,
    )
    assert res_standalone.handler == "llm"
    assert "[S1]" in res_standalone.answer
    assert len(res_standalone.sources) == 1
    assert mock_llm.calls[0]["chat_history"] == []

    # Referential follow-up DOES forward truncated intent history
    res_followup = answer_question(
        "What about its AI strategy?",
        permanent_store=None,
        session_store=store,
        chat_messages=[
            {"role": "user", "content": "What priorities did Infosys clients focus on in 2024-25?"}
        ],
        llm_client=mock_llm,
    )
    assert res_followup.handler == "llm"
    assert len(mock_llm.calls[1]["chat_history"]) == 1

    # Exception from LLM is sanitized safely
    err_llm = MockLLMClient(RuntimeError("Connection refused with api_key=gsk_supersecret"))
    res_err = answer_question(
        "Explain Infosys cloud strategy in 2024-25",
        permanent_store=None,
        session_store=store,
        llm_client=err_llm,
    )
    assert res_err.handler == "llm_error"
    assert "gsk_supersecret" not in res_err.answer
    store.close()
