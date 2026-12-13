"""End-to-end question answering pipeline orchestrating routing, deterministic handlers, retrieval, and safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.config import TOP_K_RETRIEVAL
from src.deterministic import (
    CitationSource,
    is_document_inventory_question,
    run_pre_llm_deterministic_handlers,
)
from src.llm_client import GroqLLMClient, LLMClientProtocol, build_evidence_payload
from src.response_safety import (
    check_fiscal_availability,
    sanitize_llm_error,
    verify_and_finalize_response,
)
from src.retrieval import retrieve_relevant_chunks
from src.routing import route_query
from src.storage import PermanentStore, SessionStore, StoredChunk, StoredDocument


@dataclass
class QueryResponse:
    """Structured response returned by the ReportLens QA pipeline."""

    answer: str
    sources: list[CitationSource] = field(default_factory=list)
    handler: str = "llm"
    resolved_query: str = ""
    authorized_scopes: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    save_pending_question: str | None = None
    clear_pending: bool = False
    error: str | None = None


def select_documents_by_tier(
    *,
    permanent_store: PermanentStore | None,
    session_store: SessionStore | None,
    tier_filter: str = "all",
) -> list[StoredDocument]:
    """Collect documents allowed by the sidebar tier filter ('all' | 'permanent' | 'uploads')."""
    docs: list[StoredDocument] = []
    if tier_filter in ("all", "permanent") and permanent_store is not None:
        docs.extend(permanent_store.list_documents())
    if tier_filter in ("all", "uploads") and session_store is not None:
        docs.extend(session_store.list_documents())
    return docs


def _load_authorized_chunks(
    authorized_docs: Sequence[StoredDocument],
    permanent_store: PermanentStore | None,
    session_store: SessionStore | None,
) -> list[StoredChunk]:
    chunks: list[StoredChunk] = []
    perm_ids = [d.doc_id for d in authorized_docs if d.tier == "permanent"]
    sess_ids = [d.doc_id for d in authorized_docs if d.tier == "session"]
    if permanent_store and perm_ids:
        chunks.extend(permanent_store.get_chunks_for_documents(doc_ids=perm_ids))
    if session_store and sess_ids:
        chunks.extend(session_store.get_chunks_for_documents(doc_ids=sess_ids))
    return chunks


def answer_question(
    question: str,
    *,
    permanent_store: PermanentStore | None,
    session_store: SessionStore | None,
    tier_filter: str = "all",
    sidebar_company: str = "auto",
    chat_messages: Sequence[dict[str, str]] = (),
    pending_question: str | None = None,
    llm_client: LLMClientProtocol | None = None,
    top_k: int = TOP_K_RETRIEVAL,
) -> QueryResponse:
    """Run the full ReportLens QA pipeline from routing through safety verification."""
    docs_in_scope = select_documents_by_tier(
        permanent_store=permanent_store,
        session_store=session_store,
        tier_filter=tier_filter,
    )
    if not docs_in_scope:
        return QueryResponse(
            answer="No documents are currently available in the selected search scope.",
            handler="empty_scope",
            resolved_query=question,
            clear_pending=bool(pending_question),
        )

    user_history = [
        str(m.get("content", ""))
        for m in chat_messages
        if m.get("role") == "user" and str(m.get("content", "")).strip()
    ]
    is_inventory = is_document_inventory_question(question)

    routing = route_query(
        question,
        docs_in_scope=docs_in_scope,
        sidebar_selection=sidebar_company,
        user_history=user_history,
        pending_question=pending_question,
        is_inventory_query=is_inventory,
    )

    if routing.needs_clarification:
        return QueryResponse(
            answer=routing.clarification_prompt,
            handler="clarification",
            resolved_query=routing.resolved_query,
            needs_clarification=True,
            save_pending_question=routing.save_pending_question,
            clear_pending=routing.clear_pending,
        )

    if not routing.authorized_docs:
        return QueryResponse(
            answer=(
                "No matching documents were found in the selected scope for that company or file."
            ),
            handler="no_matching_docs",
            resolved_query=routing.resolved_query,
            clear_pending=routing.clear_pending,
        )

    resolved_q = routing.resolved_query
    has_session_uploads = (
        session_store is not None and session_store.document_count() > 0
    )

    # Check inventory again on resolved query if clarification completed into an inventory query
    if is_inventory or is_document_inventory_question(resolved_q):
        det_inv = run_pre_llm_deterministic_handlers(
            resolved_q,
            authorized_docs=routing.authorized_docs,
            authorized_chunks=[],
            all_scope_docs=docs_in_scope,
            has_active_session_uploads=has_session_uploads,
        )
        if det_inv is not None:
            return QueryResponse(
                answer=det_inv.answer,
                sources=det_inv.sources,
                handler=det_inv.handler_name,
                resolved_query=resolved_q,
                authorized_scopes=routing.authorized_scopes,
                clear_pending=routing.clear_pending,
            )

    # Run pre-LLM deterministic handlers (guards + financial extractors)
    auth_chunks = _load_authorized_chunks(
        routing.authorized_docs, permanent_store, session_store
    )
    det_result = run_pre_llm_deterministic_handlers(
        resolved_q,
        authorized_docs=routing.authorized_docs,
        authorized_chunks=auth_chunks,
        all_scope_docs=docs_in_scope,
        has_active_session_uploads=has_session_uploads,
    )
    if det_result is not None:
        return QueryResponse(
            answer=det_result.answer,
            sources=det_result.sources,
            handler=det_result.handler_name,
            resolved_query=resolved_q,
            authorized_scopes=routing.authorized_scopes,
            clear_pending=routing.clear_pending,
        )

    # Pre-call fiscal availability check
    fiscal_refusal = check_fiscal_availability(resolved_q, routing.authorized_docs)
    if fiscal_refusal is not None:
        return QueryResponse(
            answer=fiscal_refusal,
            handler="fiscal_availability_guard",
            resolved_query=resolved_q,
            authorized_scopes=routing.authorized_scopes,
            clear_pending=routing.clear_pending,
        )

    # Lexical retrieval + re-ranking
    hits = retrieve_relevant_chunks(
        resolved_q,
        authorized_docs=routing.authorized_docs,
        permanent_store=permanent_store,
        session_store=session_store,
        top_k=top_k,
    )
    if not hits:
        return QueryResponse(
            answer=(
                "I could not find relevant passages in the selected documents to answer your question."
            ),
            handler="no_retrieval_hits",
            resolved_query=resolved_q,
            authorized_scopes=routing.authorized_scopes,
            clear_pending=routing.clear_pending,
        )

    evidence_blocks, sources = build_evidence_payload(hits)
    client = llm_client or GroqLLMClient()

    # Pass history (up to 4 truncated messages) ONLY for referential follow-ups
    history_for_llm: list[dict[str, str]] = []
    if routing.is_referential_followup:
        history_for_llm = [
            {"role": m["role"], "content": m["content"][:300]}
            for m in list(chat_messages)[-4:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]

    try:
        raw_answer = client.generate_answer(
            resolved_q, evidence_blocks, chat_history=history_for_llm
        )
    except Exception as exc:
        safe_msg = sanitize_llm_error(exc)
        return QueryResponse(
            answer=safe_msg,
            handler="llm_error",
            resolved_query=resolved_q,
            authorized_scopes=routing.authorized_scopes,
            clear_pending=routing.clear_pending,
            error=safe_msg,
        )

    verified = verify_and_finalize_response(
        raw_answer,
        question=resolved_q,
        sources=sources,
        authorized_docs=routing.authorized_docs,
    )
    return QueryResponse(
        answer=verified.answer,
        sources=verified.sources,
        handler="llm" if verified.passed else "safety_rejected",
        resolved_query=resolved_q,
        authorized_scopes=routing.authorized_scopes,
        clear_pending=routing.clear_pending,
        error=verified.rejection_reason,
    )
