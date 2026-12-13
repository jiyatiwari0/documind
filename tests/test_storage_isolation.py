"""Tests for two-tier storage, permanent read-only mode, session isolation, and FTS5 deletion."""

from __future__ import annotations

import sqlite3

import pytest

from src.storage import ChunkInput, PermanentIndexWriter, SessionStore, open_permanent_db


def test_permanent_db_opened_strictly_read_only(tmp_path) -> None:
    db_path = tmp_path / "permanent_index.db"
    writer = PermanentIndexWriter(db_path)
    writer.add_document(
        filename="tcs-annual-report-2024-25.pdf",
        source_type="pdf",
        company="TCS",
        scope_key="company:TCS",
        fiscal_year="2024-25",
        page_count=10,
        row_count=0,
        byte_size=1024,
        sha256="abc123",
        chunks=[ChunkInput(0, 1, "Page 1", "text", "TCS consolidated revenue was 255324 crore.")],
    )
    writer.optimize_and_close()

    perm = open_permanent_db(db_path)
    assert perm is not None
    assert len(perm.list_documents()) == 1
    assert len(perm.search_fts('"revenue"')) == 1

    with pytest.raises(sqlite3.OperationalError):
        perm.conn.execute("DELETE FROM documents")
    perm.close()


def test_session_isolation_single_delete_and_clear() -> None:
    sess1 = SessionStore()
    sess2 = SessionStore()

    d1 = sess1.add_document(
        filename="infosys-2024-25.pdf",
        source_type="pdf",
        company="Infosys",
        scope_key="company:Infosys",
        fiscal_year="2024-25",
        page_count=5,
        row_count=0,
        byte_size=500,
        sha256="h1",
        chunks=[ChunkInput(0, 1, "Page 1", "text", "Infosys unique token ALPHA123.")],
    )
    d2 = sess1.add_document(
        filename="wipro-2024-25.pdf",
        source_type="pdf",
        company="Wipro",
        scope_key="company:Wipro",
        fiscal_year="2024-25",
        page_count=5,
        row_count=0,
        byte_size=500,
        sha256="h2",
        chunks=[ChunkInput(0, 1, "Page 1", "text", "Wipro unique token BETA456.")],
    )

    assert sess1.document_count() == 2
    assert sess2.document_count() == 0
    assert len(sess2.search_fts('"ALPHA123"')) == 0

    assert sess1.remove_document(d1) is True
    assert sess1.document_count() == 1
    assert len(sess1.search_fts('"ALPHA123"')) == 0
    assert len(sess1.search_fts('"BETA456"')) == 1

    sess1.clear()
    assert sess1.document_count() == 0
    assert sess1.count_chunks() == 0
    assert len(sess1.search_fts('"BETA456"')) == 0
    sess1.close()
    sess2.close()
