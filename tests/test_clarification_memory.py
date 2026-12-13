"""Tests for clarification completion and intent-only conversational memory."""

from __future__ import annotations

from src.routing import route_query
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
            page_count=100,
            row_count=0,
            byte_size=1000,
            sha256="t1",
        ),
        StoredDocument(
            tier="session",
            doc_id=2,
            doc_uid="s1",
            filename="infosys-2024-25.pdf",
            source_type="pdf",
            company="Infosys",
            scope_key="company:Infosys",
            fiscal_year="2024-25",
            page_count=100,
            row_count=0,
            byte_size=1000,
            sha256="i1",
        ),
    ]


def test_clarification_completion_and_discard_on_new_question() -> None:
    docs = _docs()
    first = route_query("Annual revenues?", docs_in_scope=docs)
    assert first.needs_clarification is True
    assert first.save_pending_question == "Annual revenues?"

    completed = route_query(
        "Infosys please",
        docs_in_scope=docs,
        pending_question=first.save_pending_question,
    )
    assert completed.needs_clarification is False
    assert completed.clear_pending is True
    assert "Infosys" in completed.resolved_query
    assert [d.company for d in completed.authorized_docs] == ["Infosys"]

    # Substantive new question discards old pending topic
    new_q = route_query(
        "What were TCS total expenses in 2024-25?",
        docs_in_scope=docs,
        pending_question=first.save_pending_question,
    )
    assert new_q.clear_pending is True
    assert [d.company for d in new_q.authorized_docs] == ["TCS"]
    assert "Annual revenues" not in new_q.resolved_query


def test_intent_only_memory_yoy_expansion_and_comparison_stop() -> None:
    docs = _docs()
    # YoY comparison expansion
    yoy = route_query(
        "How much did it increase in 2024-25?",
        docs_in_scope=docs,
        user_history=["What was Infosys revenue in 2023-24?"],
    )
    assert yoy.is_referential_followup is True
    assert [d.company for d in yoy.authorized_docs] == ["Infosys"]
    assert "2024-25" in yoy.resolved_query and "2023-24" in yoy.resolved_query
    assert "Compare" in yoy.resolved_query

    # Stops scanning if previous turn was a multi-company comparison
    blocked = route_query(
        "What about its profit?",
        docs_in_scope=docs,
        user_history=[
            "What was TCS revenue in 2023-24?",
            "Compare TCS and Infosys revenue in 2024-25",
        ],
    )
    assert blocked.needs_clarification is True
