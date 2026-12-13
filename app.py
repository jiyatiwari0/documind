"""Streamlit web application for ReportLens AI."""

from __future__ import annotations

import streamlit as st

from src.config import (
    MAX_CSV_MB,
    MAX_PDF_MB,
    MAX_TOTAL_UPLOAD_MB,
    MAX_UPLOAD_FILES,
    PERMANENT_DB_PATH,
    get_groq_api_key,
)
from src.csv_ingest import CSVValidationError, extract_runtime_csv
from src.metadata import infer_company_and_scope, infer_reporting_year_from_filename
from src.pdf_ingest import PDFValidationError, extract_runtime_pdf
from src.pipeline import answer_question, select_documents_by_tier
from src.routing import build_scope_groups, get_scope_label
from src.storage import PermanentStore, SessionStore, open_permanent_db
from src.upload_policy import RawUploadFile, preflight_upload_batch

st.set_page_config(
    page_title="ReportLens AI",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_permanent_store() -> PermanentStore | None:
    """Open the bundled permanent FTS5 database in strict read-only mode."""
    return open_permanent_db(PERMANENT_DB_PATH)


def _init_session_state() -> None:
    if "session_store" not in st.session_state:
        st.session_state.session_store = SessionStore()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "upload_feedback" not in st.session_state:
        st.session_state.upload_feedback = None


def _reset_chat_state() -> None:
    st.session_state.messages = []
    st.session_state.pending_question = None


def _index_uploaded_files(uploaded_files: list, session_store: SessionStore) -> dict[str, list[str] | str]:
    raw_batch = [
        RawUploadFile(
            name=f.name,
            data=f.getvalue(),
            size_hint=getattr(f, "size", None),
        )
        for f in uploaded_files
    ]
    preflight = preflight_upload_batch(
        raw_batch,
        existing_hashes=session_store.get_existing_hashes(),
        existing_count=session_store.document_count(),
        existing_bytes=session_store.total_bytes_used(),
    )

    feedback: dict[str, list[str] | str] = {
        "indexed": [],
        "skipped": list(preflight.skipped_duplicates),
        "errors": [f"{err.filename}: {err.reason}" for err in preflight.rejected],
        "batch_error": preflight.batch_error or "",
    }

    if preflight.batch_error or not preflight.accepted:
        return feedback

    progress_bar = st.sidebar.progress(0.0, text="Starting indexing...")
    total_files = len(preflight.accepted)

    for idx, item in enumerate(preflight.accepted):
        base_pct = idx / total_files
        span = 1.0 / total_files

        def _on_prog(curr: int, total: int, _base=base_pct, _span=span, _name=item.filename) -> None:
            frac = min(1.0, _base + _span * (curr / max(1, total)))
            progress_bar.progress(frac, text=f"Indexing {_name} ({curr}/{total})...")

        try:
            company, scope_key = infer_company_and_scope(
                item.filename, tier="session", doc_uid_hint=item.sha256[:12]
            )
            if item.extension == ".pdf":
                extracted = extract_runtime_pdf(
                    item.data, filename=item.filename, on_progress=_on_prog
                )
                fy = infer_reporting_year_from_filename(item.filename)
                session_store.add_document(
                    filename=item.filename,
                    source_type="pdf",
                    company=company,
                    scope_key=scope_key,
                    fiscal_year=fy,
                    page_count=extracted.page_count,
                    row_count=0,
                    byte_size=item.byte_size,
                    sha256=item.sha256,
                    chunks=extracted.chunks,
                )
                feedback["indexed"].append(
                    f"{item.filename} ({extracted.page_count} pages, {len(extracted.chunks)} chunks)"
                )
            else:
                extracted_csv = extract_runtime_csv(
                    item.data, filename=item.filename, on_progress=_on_prog
                )
                session_store.add_document(
                    filename=item.filename,
                    source_type="csv",
                    company=company,
                    scope_key=scope_key,
                    fiscal_year="",
                    page_count=0,
                    row_count=extracted_csv.row_count,
                    byte_size=item.byte_size,
                    sha256=item.sha256,
                    chunks=extracted_csv.chunks,
                    metadata={"columns": extracted_csv.column_names},
                )
                feedback["indexed"].append(
                    f"{item.filename} ({extracted_csv.row_count:,} rows, {len(extracted_csv.chunks)} chunks)"
                )
        except (PDFValidationError, CSVValidationError) as exc:
            feedback["errors"].append(f"{item.filename}: {exc}")
        except Exception as exc:
            feedback["errors"].append(f"{item.filename}: Unexpected error ({exc})")

    progress_bar.progress(1.0, text="Indexing complete.")
    progress_bar.empty()
    return feedback


def main() -> None:
    _init_session_state()
    perm_store = get_permanent_store()
    session_store: SessionStore = st.session_state.session_store

    perm_docs = perm_store.list_documents() if perm_store else []
    sess_docs = session_store.list_documents()

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("ReportLens AI")
        st.caption("Grounded multi-document corporate & dataset Q&A")

        # 1. Permanent Reports Status
        st.subheader("Permanent Reports")
        if perm_store is None or not perm_docs:
            st.warning(
                "Permanent TCS reports database is not loaded.\n\n"
                "Place the source PDFs in `data/pdfs/` and run:\n"
                "`python scripts/build_permanent_index.py`"
            )
        else:
            st.success(f"{len(perm_docs)} permanent report(s) loaded")
            with st.expander("View permanent reports", expanded=False):
                for doc in perm_docs:
                    fy_note = f" ({doc.fiscal_year})" if doc.fiscal_year else ""
                    st.markdown(f"- `{doc.filename}`{fy_note} — {doc.page_count} pages")

        st.divider()

        # 2. Private File Uploader
        st.subheader("Private Session Uploads")
        st.caption(
            f"Up to {MAX_UPLOAD_FILES} files ({MAX_TOTAL_UPLOAD_MB} MiB total). "
            f"PDF ≤ {MAX_PDF_MB} MiB, CSV ≤ {MAX_CSV_MB} MiB."
        )
        uploaded = st.file_uploader(
            "Upload PDF or CSV files",
            type=["pdf", "csv"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
        )
        if st.button("Index uploaded files", type="primary", use_container_width=True, disabled=not uploaded):
            st.session_state.upload_feedback = _index_uploaded_files(uploaded, session_store)
            st.session_state.uploader_key += 1
            st.rerun()

        if st.session_state.upload_feedback:
            fb = st.session_state.upload_feedback
            if fb.get("batch_error"):
                st.error(fb["batch_error"])
            if fb.get("indexed"):
                st.success("Indexed:\n" + "\n".join(f"- {item}" for item in fb["indexed"]))
            if fb.get("skipped"):
                st.info("Skipped duplicates:\n" + "\n".join(f"- {name}" for name in fb["skipped"]))
            if fb.get("errors"):
                st.error("Validation errors:\n" + "\n".join(f"- {err}" for err in fb["errors"]))
            st.session_state.upload_feedback = None

        # 3. Document Management
        sess_docs = session_store.list_documents()
        if sess_docs:
            st.markdown("**Active private uploads:**")
            for doc in sess_docs:
                col_info, col_btn = st.columns([4, 1])
                with col_info:
                    detail = (
                        f"{doc.page_count} pages"
                        if doc.source_type == "pdf"
                        else f"{doc.row_count:,} rows"
                    )
                    st.markdown(f"`{doc.filename}` ({detail})")
                with col_btn:
                    if st.button("✕", key=f"rm_doc_{doc.doc_id}", help=f"Remove {doc.filename}"):
                        session_store.remove_document(doc.doc_id)
                        _reset_chat_state()
                        st.rerun()

        ctrl_col1, ctrl_col2 = st.columns(2)
        with ctrl_col1:
            if st.button("Clear uploads", use_container_width=True, disabled=not sess_docs):
                session_store.clear()
                _reset_chat_state()
                st.session_state.uploader_key += 1
                st.rerun()
        with ctrl_col2:
            if st.button("New chat", use_container_width=True):
                _reset_chat_state()
                st.rerun()

        st.divider()

        # 4. Search Scope & Company Filter
        st.subheader("Search Scope & Filter")
        scope_options = {
            "All available documents": "all",
            "Permanent reports only": "permanent",
            "My uploads only": "uploads",
        }
        selected_tier_label = st.radio(
            "Document tier",
            options=list(scope_options.keys()),
            index=0,
        )
        tier_filter = scope_options[selected_tier_label]

        docs_in_tier = select_documents_by_tier(
            permanent_store=perm_store,
            session_store=session_store,
            tier_filter=tier_filter,
        )
        groups = build_scope_groups(docs_in_tier)

        company_choices: list[tuple[str, str]] = [("Auto (detect from question)", "auto")]
        for sk, group_docs in groups.items():
            company_choices.append((get_scope_label(sk, group_docs), sk))
        if len(groups) > 1:
            company_choices.append(("Compare mode (multi-company)", "compare"))

        choice_labels = [lbl for lbl, _ in company_choices]
        selected_company_lbl = st.selectbox(
            "Company / file",
            options=choice_labels,
            index=0,
        )
        sidebar_company = dict(company_choices)[selected_company_lbl]

    # ------------------------------------------------------------------
    # Main Workspace
    # ------------------------------------------------------------------
    st.header("ReportLens AI — Financial & Dataset Q&A")

    # Readiness & Credential Checks
    status_col1, status_col2 = st.columns(2)
    with status_col1:
        st.info(
            f"**Active knowledge base:** {len(perm_docs)} permanent report(s) · "
            f"{len(sess_docs)} private upload(s)"
        )
    with status_col2:
        if get_groq_api_key():
            st.success("Groq API key configured and ready.")
        else:
            st.warning(
                "`GROQ_API_KEY` is missing. Deterministic financial & inventory queries still work, "
                "but analytical LLM answers require setting `GROQ_API_KEY` in `.streamlit/secrets.toml` or `.env`."
            )

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources = msg.get("sources") or []
            if msg["role"] == "assistant" and sources:
                with st.expander("Evidence and citations", expanded=False):
                    for src in sources:
                        st.markdown(
                            f"**[{src['source_id']}]** `{src['filename']}` — {src['location']}"
                        )
                        if src.get("excerpt"):
                            st.caption(src["excerpt"])

    # Chat input
    user_prompt = st.chat_input("Ask a question about annual reports or uploaded CSV datasets...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing documents..."):
                response = answer_question(
                    user_prompt,
                    permanent_store=perm_store,
                    session_store=session_store,
                    tier_filter=tier_filter,
                    sidebar_company=sidebar_company,
                    chat_messages=st.session_state.messages[:-1],
                    pending_question=st.session_state.pending_question,
                )

            if response.clear_pending:
                st.session_state.pending_question = None
            if response.save_pending_question:
                st.session_state.pending_question = response.save_pending_question

            st.markdown(response.answer)

            serialized_sources = [
                {
                    "source_id": s.source_id,
                    "filename": s.filename,
                    "location": s.location,
                    "excerpt": s.excerpt,
                }
                for s in response.sources
            ]
            if serialized_sources:
                with st.expander("Evidence and citations", expanded=False):
                    for src in serialized_sources:
                        st.markdown(
                            f"**[{src['source_id']}]** `{src['filename']}` — {src['location']}"
                        )
                        if src.get("excerpt"):
                            st.caption(src["excerpt"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response.answer,
                "sources": serialized_sources,
            }
        )


if __name__ == "__main__":
    main()
