"""Runtime PDF extraction, overlapping chunking, and modular table-aware pipeline."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Callable

import pymupdf as fitz  # PyMuPDF

from src.config import (
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    RUNTIME_CHUNK_CHARS,
    RUNTIME_CHUNK_OVERLAP_CHARS,
    SPARSE_PAGE_CHAR_THRESHOLD,
    IngestionSettings,
)
from src.metadata import infer_reporting_year_from_filename
from src.storage import ChunkInput


class PDFValidationError(ValueError):
    """Domain validation error raised for malformed, locked, or unsupported PDFs."""


@dataclass(frozen=True)
class PageDiagnostics:
    """Quality diagnostics for a single extracted PDF page."""

    page_number: int
    char_count: int
    is_blank: bool
    is_sparse: bool
    has_encoding_corruption: bool
    printed_page_number: str | None = None


@dataclass(frozen=True)
class PDFMetadata:
    """Best-effort metadata extracted without guessing unknown fields."""

    title: str = ""
    fiscal_period: str = ""
    document_type: str = ""
    author: str = ""
    company: str = ""


@dataclass
class ExtractedPDFResult:
    """Output of runtime or modular PDF extraction."""

    page_count: int
    chunks: list[ChunkInput]
    diagnostics: list[PageDiagnostics] = field(default_factory=list)
    metadata: PDFMetadata = field(default_factory=PDFMetadata)
    skipped_pages: list[int] = field(default_factory=list)


def normalize_page_text(raw_text: str) -> str:
    """Normalize PDF page whitespace while preserving paragraph boundaries."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines down to a paragraph break
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def split_text_overlapping(
    text: str,
    *,
    max_chars: int = RUNTIME_CHUNK_CHARS,
    overlap_chars: int = RUNTIME_CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph/sentence breaks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)
    safe_overlap = max(0, min(overlap_chars, max_chars // 2))

    while start < text_len:
        end = min(text_len, start + max_chars)
        if end < text_len:
            window = cleaned[start:end]
            # Prefer paragraph break, then line break, then sentence end, then space
            split_pos = -1
            min_break = int(max_chars * 0.45)
            for sep in ("\n\n", "\n", ". ", "! ", "? ", " "):
                idx = window.rfind(sep)
                if idx >= min_break:
                    split_pos = idx + (1 if sep in (". ", "! ", "? ") else len(sep))
                    break
            if split_pos > 0:
                end = start + split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(start + 1, end - safe_overlap)
        # Align next_start to whitespace boundary if nearby so words aren't severed
        if next_start > start + 1 and next_start < text_len:
            space_idx = cleaned.find(" ", next_start, min(text_len, next_start + 30))
            if space_idx != -1 and space_idx < end:
                next_start = space_idx + 1
        start = next_start

    return chunks


def _validate_pdf_bytes(
    data: bytes,
    *,
    max_bytes: int | None = MAX_PDF_BYTES,
    max_pages: int | None = MAX_PDF_PAGES,
) -> fitz.Document:
    """Validate raw PDF bytes and return an opened PyMuPDF Document."""
    if not data:
        raise PDFValidationError("PDF file is empty.")
    if max_bytes is not None and len(data) > max_bytes:
        mb = max_bytes // (1024 * 1024)
        raise PDFValidationError(f"PDF exceeds the {mb} MiB size limit.")

    header_window = data[:1024]
    if b"%PDF-" not in header_window:
        raise PDFValidationError("Invalid PDF file signature (%PDF- header not found).")

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PDFValidationError(f"Unable to parse PDF file: {exc}") from exc

    if doc.is_encrypted or doc.needs_pass:
        doc.close()
        raise PDFValidationError(
            "Password-protected or encrypted PDFs are not supported."
        )

    if doc.page_count <= 0:
        doc.close()
        raise PDFValidationError("PDF contains zero pages.")

    if max_pages is not None and doc.page_count > max_pages:
        count = doc.page_count
        doc.close()
        raise PDFValidationError(
            f"PDF has {count} pages, exceeding the {max_pages}-page session limit."
        )

    return doc


def extract_runtime_pdf(
    data: bytes,
    *,
    filename: str = "document.pdf",
    max_bytes: int | None = MAX_PDF_BYTES,
    max_pages: int | None = MAX_PDF_PAGES,
    chunk_chars: int = RUNTIME_CHUNK_CHARS,
    overlap_chars: int = RUNTIME_CHUNK_OVERLAP_CHARS,
    on_progress: Callable[[int, int], None] | None = None,
) -> ExtractedPDFResult:
    """Extract page-bounded overlapping chunks from a PDF for runtime indexing."""
    doc = _validate_pdf_bytes(data, max_bytes=max_bytes, max_pages=max_pages)
    page_count = doc.page_count
    chunks: list[ChunkInput] = []
    skipped_pages: list[int] = []
    diagnostics: list[PageDiagnostics] = []
    chunk_counter = 0

    try:
        for idx in range(page_count):
            page_num = idx + 1
            if on_progress is not None:
                on_progress(page_num, page_count)
            try:
                page = doc.load_page(idx)
                raw = page.get_text("text", sort=True)
            except Exception:
                skipped_pages.append(page_num)
                continue

            normalized = normalize_page_text(raw)
            diag = analyze_page_quality(page_num, normalized)
            diagnostics.append(diag)

            if not normalized:
                continue

            for piece in split_text_overlapping(
                normalized, max_chars=chunk_chars, overlap_chars=overlap_chars
            ):
                chunks.append(
                    ChunkInput(
                        chunk_index=chunk_counter,
                        page_or_row=page_num,
                        location_label=f"Page {page_num}",
                        chunk_kind="text",
                        text=piece,
                    )
                )
                chunk_counter += 1
    finally:
        doc.close()

    if not chunks:
        raise PDFValidationError(
            f"No extractable text found in '{filename}'. "
            "Scanned image-only PDFs require OCR before uploading."
        )

    return ExtractedPDFResult(
        page_count=page_count,
        chunks=chunks,
        diagnostics=diagnostics,
        skipped_pages=skipped_pages,
    )


def analyze_page_quality(
    page_number: int,
    text: str,
    *,
    sparse_threshold: int = SPARSE_PAGE_CHAR_THRESHOLD,
) -> PageDiagnostics:
    """Inspect extracted page text for blank/sparse pages, corruption, and page numbers."""
    stripped = (text or "").strip()
    char_count = len(stripped)
    is_blank = char_count == 0
    is_sparse = 0 < char_count < sparse_threshold
    has_corruption = "\ufffd" in text or any(
        ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in text
    )

    printed_page: str | None = None
    if stripped:
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        candidates = lines[:2] + (lines[-2:] if len(lines) > 2 else [])
        for candidate in candidates:
            m = re.fullmatch(r"(?:page\s*)?(\d{1,4})(?:\s*of\s*\d{1,4})?", candidate, re.I)
            if m:
                printed_page = m.group(1)
                break

    return PageDiagnostics(
        page_number=page_number,
        char_count=char_count,
        is_blank=is_blank,
        is_sparse=is_sparse,
        has_encoding_corruption=has_corruption,
        printed_page_number=printed_page,
    )


def _extract_pdf_metadata(doc: fitz.Document, opening_text: str, filename: str) -> PDFMetadata:
    """Extract best-effort PDF metadata without guessing unknown fields."""
    meta = doc.metadata or {}
    title = str(meta.get("title") or "").strip()
    author = str(meta.get("author") or "").strip()

    fiscal_period = infer_reporting_year_from_filename(filename)
    if not fiscal_period and opening_text:
        m = re.search(r"\b(20\d{2}\s*[-–]\s*\d{2,4})\b", opening_text)
        if m:
            fiscal_period = re.sub(r"\s+", "", m.group(1)).replace("–", "-")

    lower_open = opening_text.lower()
    doc_type = ""
    if "annual report" in lower_open or "integrated annual report" in lower_open:
        doc_type = "Annual Report"
    elif "quarterly" in lower_open or "financial results" in lower_open:
        doc_type = "Financial Results"

    # Intentionally leave company blank rather than guessing from embedded metadata.
    return PDFMetadata(
        title=title,
        fiscal_period=fiscal_period,
        document_type=doc_type,
        author=author,
        company="",
    )


def _split_table_rows_with_header(
    table_rows: list[list[str | None]],
    *,
    page_num: int,
    max_chars: int,
) -> list[str]:
    """Format extracted table into pipe-delimited chunks repeating header row."""
    cleaned_rows: list[list[str]] = []
    for row in table_rows:
        cells = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return []

    header = " | ".join(cleaned_rows[0])
    body_lines = [" | ".join(r) for r in cleaned_rows[1:]]
    header_block = f"[Table Page {page_num}]\n{header}"

    chunks: list[str] = []
    current_lines: list[str] = [header_block]
    current_len = len(header_block)

    for line in body_lines:
        if current_len + len(line) + 1 > max_chars and len(current_lines) > 1:
            chunks.append("\n".join(current_lines))
            current_lines = [header_block, line]
            current_len = len(header_block) + len(line) + 1
        else:
            current_lines.append(line)
            current_len += len(line) + 1

    if len(current_lines) > 1:
        chunks.append("\n".join(current_lines))
    return chunks


def extract_modular_table_aware_pdf(
    data: bytes,
    *,
    filename: str = "document.pdf",
    settings: IngestionSettings | None = None,
    max_bytes: int | None = MAX_PDF_BYTES,
    max_pages: int | None = MAX_PDF_PAGES,
) -> ExtractedPDFResult:
    """Modular table-aware PDF ingestion driven by IngestionSettings."""
    cfg = settings or IngestionSettings()
    # Approximate ~4 chars per token for chunk sizing
    target_chars = max(400, cfg.chunk_tokens * 4)
    overlap_chars = max(0, cfg.chunk_overlap_tokens * 4)

    doc = _validate_pdf_bytes(data, max_bytes=max_bytes, max_pages=max_pages)
    page_count = doc.page_count
    diagnostics: list[PageDiagnostics] = []
    chunks: list[ChunkInput] = []
    skipped_pages: list[int] = []
    opening_pages_text: list[str] = []
    chunk_counter = 0

    try:
        for idx in range(page_count):
            page_num = idx + 1
            try:
                page = doc.load_page(idx)
                raw_text = page.get_text("text", sort=True)
            except Exception:
                skipped_pages.append(page_num)
                continue

            normalized = normalize_page_text(raw_text)
            if page_num <= 3 and normalized:
                opening_pages_text.append(normalized)
            diagnostics.append(
                analyze_page_quality(
                    page_num, normalized, sparse_threshold=cfg.sparse_page_chars
                )
            )
            for piece in split_text_overlapping(
                normalized, max_chars=target_chars, overlap_chars=overlap_chars
            ):
                chunks.append(
                    ChunkInput(
                        chunk_index=chunk_counter,
                        page_or_row=page_num,
                        location_label=f"Page {page_num}",
                        chunk_kind="text",
                        text=piece,
                    )
                )
                chunk_counter += 1

        pdf_meta = _extract_pdf_metadata(doc, "\n".join(opening_pages_text), filename)
    finally:
        doc.close()

    # Best-effort line-based table extraction using pdfplumber
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as plumber_pdf:
            for idx, plumber_page in enumerate(plumber_pdf.pages):
                page_num = idx + 1
                try:
                    tables = plumber_page.extract_tables() or []
                except Exception:
                    continue
                for tbl in tables:
                    for tbl_chunk in _split_table_rows_with_header(
                        tbl, page_num=page_num, max_chars=target_chars
                    ):
                        chunks.append(
                            ChunkInput(
                                chunk_index=chunk_counter,
                                page_or_row=page_num,
                                location_label=f"Page {page_num}",
                                chunk_kind="table",
                                text=tbl_chunk,
                            )
                        )
                        chunk_counter += 1
    except Exception:
        # Table extraction is best-effort; fallback cleanly to text chunks
        pass

    if not chunks:
        raise PDFValidationError(
            f"No extractable text found in '{filename}'. "
            "Scanned image-only PDFs require OCR before uploading."
        )

    return ExtractedPDFResult(
        page_count=page_count,
        chunks=chunks,
        diagnostics=diagnostics,
        metadata=pdf_meta,
        skipped_pages=skipped_pages,
    )
