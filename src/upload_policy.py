"""Upload preflight validation, sanitization, deduplication, and quota checks."""

from __future__ import annotations

import hashlib
import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from src.config import (
    MAX_CSV_BYTES,
    MAX_CSV_MB,
    MAX_FILENAME_LENGTH,
    MAX_PDF_BYTES,
    MAX_PDF_MB,
    MAX_TOTAL_UPLOAD_BYTES,
    MAX_TOTAL_UPLOAD_MB,
    MAX_UPLOAD_FILES,
)

ALLOWED_EXTENSIONS = {".pdf", ".csv"}


@dataclass(frozen=True)
class RawUploadFile:
    """Uploaded file payload before preflight validation."""

    name: str
    data: bytes
    size_hint: int | None = None


@dataclass(frozen=True)
class ValidatedUploadFile:
    """Sanitized and policy-approved upload ready for parsing and indexing."""

    filename: str
    extension: str
    data: bytes
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class FilePreflightError:
    """Validation failure for an individual uploaded file."""

    filename: str
    reason: str


@dataclass
class BatchPreflightResult:
    """Outcome of preflight validation across an upload batch."""

    accepted: list[ValidatedUploadFile] = field(default_factory=list)
    skipped_duplicates: list[str] = field(default_factory=list)
    rejected: list[FilePreflightError] = field(default_factory=list)
    batch_error: str | None = None


def sanitize_filename(raw_name: str, max_length: int = MAX_FILENAME_LENGTH) -> str:
    """Strip directory paths and control characters, preserving extension."""
    cleaned = (raw_name or "").replace("\\", "/")
    base = cleaned.rsplit("/", 1)[-1]
    printable = "".join(
        ch
        for ch in base
        if ch.isprintable() and unicodedata.category(ch)[0] != "C"
    ).strip()
    # Collapse potentially dangerous path remnants
    printable = printable.replace("..", ".").strip(". ")
    if not printable:
        return "uploaded_file"

    if len(printable) <= max_length:
        return printable

    stem, ext = os.path.splitext(printable)
    ext = ext[:16]
    keep_stem = max(1, max_length - len(ext))
    return f"{stem[:keep_stem]}{ext}"


def compute_sha256(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of file bytes."""
    return hashlib.sha256(data).hexdigest()


def preflight_upload_batch(
    files: Sequence[RawUploadFile],
    *,
    existing_hashes: set[str] | None = None,
    existing_count: int = 0,
    existing_bytes: int = 0,
) -> BatchPreflightResult:
    """Validate filenames, extensions, per-file size caps, deduplication, and batch quotas.

    Individual malformed files fail independently without blocking valid files in the batch.
    Exceeding the 5-file count or 50 MiB total session cap rejects the entire new batch cleanly.
    """
    result = BatchPreflightResult()
    seen_hashes = set(existing_hashes or set())

    for item in files:
        safe_name = sanitize_filename(item.name)
        ext = Path(safe_name).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            result.rejected.append(
                FilePreflightError(
                    filename=safe_name,
                    reason="Unsupported file type. Only .pdf and .csv files are allowed.",
                )
            )
            continue

        actual_bytes = len(item.data)
        hinted_bytes = item.size_hint if item.size_hint is not None else actual_bytes
        effective_bytes = max(actual_bytes, hinted_bytes)

        if actual_bytes == 0:
            result.rejected.append(
                FilePreflightError(filename=safe_name, reason="File is empty (0 bytes).")
            )
            continue

        if ext == ".pdf" and effective_bytes > MAX_PDF_BYTES:
            result.rejected.append(
                FilePreflightError(
                    filename=safe_name,
                    reason=f"PDF exceeds the {MAX_PDF_MB} MiB per-file size limit.",
                )
            )
            continue

        if ext == ".csv" and effective_bytes > MAX_CSV_BYTES:
            result.rejected.append(
                FilePreflightError(
                    filename=safe_name,
                    reason=f"CSV exceeds the {MAX_CSV_MB} MiB per-file size limit.",
                )
            )
            continue

        digest = compute_sha256(item.data)
        if digest in seen_hashes:
            result.skipped_duplicates.append(safe_name)
            continue

        seen_hashes.add(digest)
        result.accepted.append(
            ValidatedUploadFile(
                filename=safe_name,
                extension=ext,
                data=item.data,
                byte_size=actual_bytes,
                sha256=digest,
            )
        )

    if not result.accepted:
        return result

    projected_count = existing_count + len(result.accepted)
    if projected_count > MAX_UPLOAD_FILES:
        result.batch_error = (
            f"Upload batch rejected: session limit is {MAX_UPLOAD_FILES} files "
            f"({existing_count} already uploaded, {len(result.accepted)} new)."
        )
        result.accepted.clear()
        return result

    projected_bytes = existing_bytes + sum(f.byte_size for f in result.accepted)
    if projected_bytes > MAX_TOTAL_UPLOAD_BYTES:
        result.batch_error = (
            f"Upload batch rejected: total session upload limit is "
            f"{MAX_TOTAL_UPLOAD_MB} MiB."
        )
        result.accepted.clear()
        return result

    return result
