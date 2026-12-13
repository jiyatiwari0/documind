"""Two-tier isolated SQLite FTS5 storage for permanent and session documents."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_uid TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK(source_type IN ('pdf', 'csv')),
    company TEXT NOT NULL DEFAULT '',
    scope_key TEXT NOT NULL DEFAULT '',
    fiscal_year TEXT NOT NULL DEFAULT '',
    page_count INTEGER NOT NULL DEFAULT 0,
    row_count INTEGER NOT NULL DEFAULT 0,
    byte_size INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL,
    tier TEXT NOT NULL CHECK(tier IN ('permanent', 'session')),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_or_row INTEGER NOT NULL DEFAULT 0,
    location_label TEXT NOT NULL DEFAULT '',
    chunk_kind TEXT NOT NULL DEFAULT 'text',
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
"""


@dataclass(frozen=True)
class ChunkInput:
    """Chunk payload prepared for insertion into SQLite."""

    chunk_index: int
    page_or_row: int
    location_label: str
    chunk_kind: str
    text: str


@dataclass(frozen=True)
class StoredDocument:
    """Indexed document metadata retrieved from permanent or session storage."""

    tier: str
    doc_id: int
    doc_uid: str
    filename: str
    source_type: str
    company: str
    scope_key: str
    fiscal_year: str
    page_count: int
    row_count: int
    byte_size: int
    sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def global_id(self) -> str:
        return f"{self.tier}:{self.doc_id}"


@dataclass(frozen=True)
class StoredChunk:
    """Chunk retrieved from storage or FTS5 search."""

    tier: str
    chunk_id: int
    doc_id: int
    filename: str
    source_type: str
    company: str
    scope_key: str
    fiscal_year: str
    chunk_index: int
    page_or_row: int
    location_label: str
    chunk_kind: str
    text: str
    bm25_score: float = 0.0

    @property
    def global_doc_id(self) -> str:
        return f"{self.tier}:{self.doc_id}"


def _row_to_document(row: sqlite3.Row) -> StoredDocument:
    try:
        metadata = json.loads(row["metadata_json"] or "{}")
    except json.JSONDecodeError:
        metadata = {}
    return StoredDocument(
        tier=row["tier"],
        doc_id=int(row["id"]),
        doc_uid=row["doc_uid"],
        filename=row["filename"],
        source_type=row["source_type"],
        company=row["company"] or "",
        scope_key=row["scope_key"] or "",
        fiscal_year=row["fiscal_year"] or "",
        page_count=int(row["page_count"] or 0),
        row_count=int(row["row_count"] or 0),
        byte_size=int(row["byte_size"] or 0),
        sha256=row["sha256"],
        metadata=metadata,
    )


def _row_to_chunk(row: sqlite3.Row, bm25_score: float = 0.0) -> StoredChunk:
    return StoredChunk(
        tier=row["tier"],
        chunk_id=int(row["id"]),
        doc_id=int(row["doc_id"]),
        filename=row["filename"],
        source_type=row["source_type"],
        company=row["company"] or "",
        scope_key=row["scope_key"] or "",
        fiscal_year=row["fiscal_year"] or "",
        chunk_index=int(row["chunk_index"]),
        page_or_row=int(row["page_or_row"]),
        location_label=row["location_label"] or "",
        chunk_kind=row["chunk_kind"] or "text",
        text=row["text"],
        bm25_score=bm25_score,
    )


class BaseReadStore:
    """Shared read & FTS5 query operations over a SQLite connection."""

    def __init__(self, conn: sqlite3.Connection, tier: str) -> None:
        self.conn = conn
        self.tier = tier
        self.conn.row_factory = sqlite3.Row

    def list_documents(self) -> list[StoredDocument]:
        rows = self.conn.execute(
            "SELECT * FROM documents ORDER BY id ASC"
        ).fetchall()
        return [_row_to_document(r) for r in rows]

    def get_existing_hashes(self) -> set[str]:
        rows = self.conn.execute("SELECT sha256 FROM documents").fetchall()
        return {str(r["sha256"]) for r in rows}

    def search_fts(
        self,
        fts_query: str,
        doc_ids: Sequence[int] | None = None,
        limit: int = 40,
    ) -> list[StoredChunk]:
        if not fts_query.strip():
            return []
        if doc_ids is not None and len(doc_ids) == 0:
            return []

        params: list[Any] = [fts_query]
        doc_filter = ""
        if doc_ids is not None:
            placeholders = ",".join("?" for _ in doc_ids)
            doc_filter = f"AND c.doc_id IN ({placeholders})"
            params.extend(int(d) for d in doc_ids)
        params.append(int(limit))

        sql = f"""
            SELECT
                c.id, c.doc_id, c.chunk_index, c.page_or_row,
                c.location_label, c.chunk_kind, c.text,
                d.tier, d.filename, d.source_type, d.company,
                d.scope_key, d.fiscal_year,
                bm25(chunks_fts) AS rank_score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN documents d ON d.id = c.doc_id
            WHERE chunks_fts MATCH ?
            {doc_filter}
            ORDER BY rank_score ASC
            LIMIT ?
        """
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        return [_row_to_chunk(r, bm25_score=float(r["rank_score"])) for r in rows]

    def get_chunks_for_documents(
        self,
        doc_ids: Sequence[int] | None = None,
        chunk_kinds: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[StoredChunk]:
        if doc_ids is not None and len(doc_ids) == 0:
            return []

        clauses: list[str] = []
        params: list[Any] = []
        if doc_ids is not None:
            placeholders = ",".join("?" for _ in doc_ids)
            clauses.append(f"c.doc_id IN ({placeholders})")
            params.extend(int(d) for d in doc_ids)
        if chunk_kinds:
            placeholders = ",".join("?" for _ in chunk_kinds)
            clauses.append(f"c.chunk_kind IN ({placeholders})")
            params.extend(chunk_kinds)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
        sql = f"""
            SELECT
                c.id, c.doc_id, c.chunk_index, c.page_or_row,
                c.location_label, c.chunk_kind, c.text,
                d.tier, d.filename, d.source_type, d.company,
                d.scope_key, d.fiscal_year
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            {where_sql}
            ORDER BY c.doc_id ASC, c.page_or_row ASC, c.chunk_index ASC
            {limit_sql}
        """
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_chunk(r, bm25_score=0.0) for r in rows]

    def get_page_chunks(self, doc_id: int, page_number: int) -> list[StoredChunk]:
        sql = """
            SELECT
                c.id, c.doc_id, c.chunk_index, c.page_or_row,
                c.location_label, c.chunk_kind, c.text,
                d.tier, d.filename, d.source_type, d.company,
                d.scope_key, d.fiscal_year
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.doc_id = ? AND c.page_or_row = ?
            ORDER BY c.chunk_index ASC
        """
        rows = self.conn.execute(sql, (int(doc_id), int(page_number))).fetchall()
        return [_row_to_chunk(r, bm25_score=0.0) for r in rows]

    def count_chunks(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"]) if row else 0

    def close(self) -> None:
        self.conn.close()


class PermanentStore(BaseReadStore):
    """Read-only interface to the bundled permanent SQLite FTS5 database."""

    def __init__(self, db_path: Path) -> None:
        resolved = db_path.resolve()
        uri = f"file:{resolved.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        super().__init__(conn, tier="permanent")
        self.db_path = resolved


def open_permanent_db(db_path: Path) -> PermanentStore | None:
    """Open the permanent index read-only, returning None if absent or invalid."""
    if not db_path.exists() or not db_path.is_file():
        return None
    try:
        store = PermanentStore(db_path)
        # Verify expected schema is readable
        store.conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        store.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()
        return store
    except sqlite3.Error:
        return None


def _insert_document_and_chunks(
    conn: sqlite3.Connection,
    *,
    tier: str,
    filename: str,
    source_type: str,
    company: str,
    scope_key: str,
    fiscal_year: str,
    page_count: int,
    row_count: int,
    byte_size: int,
    sha256: str,
    chunks: Iterable[ChunkInput],
    metadata: dict[str, Any] | None = None,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    doc_uid = f"{tier}-{uuid.uuid4().hex[:12]}"
    meta_json = json.dumps(metadata or {}, ensure_ascii=False)
    with conn:
        cur = conn.execute(
            """
            INSERT INTO documents (
                doc_uid, filename, source_type, company, scope_key, fiscal_year,
                page_count, row_count, byte_size, sha256, tier, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_uid,
                filename,
                source_type,
                company,
                scope_key,
                fiscal_year,
                int(page_count),
                int(row_count),
                int(byte_size),
                sha256,
                tier,
                meta_json,
                now,
            ),
        )
        doc_id = int(cur.lastrowid)
        chunk_rows = [
            (
                doc_id,
                int(ch.chunk_index),
                int(ch.page_or_row),
                ch.location_label,
                ch.chunk_kind,
                ch.text,
                len(ch.text),
            )
            for ch in chunks
            if ch.text.strip()
        ]
        if chunk_rows:
            conn.executemany(
                """
                INSERT INTO chunks (
                    doc_id, chunk_index, page_or_row, location_label,
                    chunk_kind, text, char_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )
    return doc_id


class SessionStore(BaseReadStore):
    """Ephemeral, purely in-memory SQLite FTS5 store isolated per user session."""

    def __init__(self) -> None:
        conn = self._create_memory_conn()
        super().__init__(conn, tier="session")

    @staticmethod
    def _create_memory_conn() -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_SQL)
        return conn

    def add_document(
        self,
        *,
        filename: str,
        source_type: str,
        company: str,
        scope_key: str,
        fiscal_year: str,
        page_count: int,
        row_count: int,
        byte_size: int,
        sha256: str,
        chunks: Iterable[ChunkInput],
        metadata: dict[str, Any] | None = None,
    ) -> int:
        return _insert_document_and_chunks(
            self.conn,
            tier="session",
            filename=filename,
            source_type=source_type,
            company=company,
            scope_key=scope_key,
            fiscal_year=fiscal_year,
            page_count=page_count,
            row_count=row_count,
            byte_size=byte_size,
            sha256=sha256,
            chunks=chunks,
            metadata=metadata,
        )

    def remove_document(self, doc_id: int) -> bool:
        with self.conn:
            # Explicitly delete chunks first so FTS5 delete triggers always fire.
            self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (int(doc_id),))
            cur = self.conn.execute("DELETE FROM documents WHERE id = ?", (int(doc_id),))
            return cur.rowcount > 0

    def clear(self) -> None:
        """Replace the in-memory database with a completely fresh empty one."""
        try:
            self.conn.close()
        except sqlite3.Error:
            pass
        self.conn = self._create_memory_conn()

    def total_bytes_used(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(byte_size), 0) AS total FROM documents"
        ).fetchone()
        return int(row["total"]) if row else 0

    def document_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
        return int(row["cnt"]) if row else 0


class PermanentIndexWriter(BaseReadStore):
    """Writable handle used exclusively offline to build the permanent SQLite index."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_SQL)
        super().__init__(conn, tier="permanent")
        self.db_path = db_path

    def add_document(
        self,
        *,
        filename: str,
        source_type: str,
        company: str,
        scope_key: str,
        fiscal_year: str,
        page_count: int,
        row_count: int,
        byte_size: int,
        sha256: str,
        chunks: Iterable[ChunkInput],
        metadata: dict[str, Any] | None = None,
    ) -> int:
        return _insert_document_and_chunks(
            self.conn,
            tier="permanent",
            filename=filename,
            source_type=source_type,
            company=company,
            scope_key=scope_key,
            fiscal_year=fiscal_year,
            page_count=page_count,
            row_count=row_count,
            byte_size=byte_size,
            sha256=sha256,
            chunks=chunks,
            metadata=metadata,
        )

    def optimize_and_close(self) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
        self.conn.execute("VACUUM")
        self.conn.close()
