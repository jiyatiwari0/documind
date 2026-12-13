"""Tests for upload preflight validation, sanitization, deduplication, and batch quotas."""

from __future__ import annotations

from src.config import MAX_CSV_BYTES, MAX_PDF_BYTES, MAX_TOTAL_UPLOAD_BYTES
from src.upload_policy import RawUploadFile, preflight_upload_batch, sanitize_filename


def test_sanitize_filename_strips_paths_and_control_chars() -> None:
    assert sanitize_filename(r"C:\secret\path\annual_report.pdf") == "annual_report.pdf"
    assert sanitize_filename("../../etc/passwd\x00\nreport.csv") == "passwdreport.csv"
    long_name = "a" * 200 + ".pdf"
    sanitized = sanitize_filename(long_name)
    assert len(sanitized) <= 120
    assert sanitized.endswith(".pdf")


def test_preflight_independent_failures_and_deduplication() -> None:
    pdf_bytes = b"%PDF-1.4 valid content"
    csv_bytes = b"a,b\n1,2\n"
    batch = preflight_upload_batch(
        [
            RawUploadFile("report.pdf", pdf_bytes),
            RawUploadFile("report_copy.pdf", pdf_bytes),  # duplicate content hash
            RawUploadFile("empty.csv", b""),
            RawUploadFile("script.js", b"alert(1)"),
            RawUploadFile("data.csv", csv_bytes),
        ]
    )
    assert [f.filename for f in batch.accepted] == ["report.pdf", "data.csv"]
    assert batch.skipped_duplicates == ["report_copy.pdf"]
    assert len(batch.rejected) == 2
    assert batch.batch_error is None


def test_preflight_enforces_size_hints_and_caps() -> None:
    res = preflight_upload_batch(
        [
            RawUploadFile("big.pdf", b"%PDF-1.4 small", size_hint=MAX_PDF_BYTES + 1),
            RawUploadFile("big.csv", b"a,b\n1,2\n", size_hint=MAX_CSV_BYTES + 1),
        ]
    )
    assert not res.accepted
    assert len(res.rejected) == 2


def test_preflight_rejects_entire_batch_on_file_count_or_total_bytes() -> None:
    files = [
        RawUploadFile(f"f{i}.csv", f"col\n{i}\n".encode("utf-8"))
        for i in range(4)
    ]
    # Already have 2 files -> adding 4 exceeds 5-file cap
    res_count = preflight_upload_batch(files, existing_count=2, existing_bytes=100)
    assert res_count.batch_error is not None
    assert res_count.accepted == []

    # Exceed 50 MiB total cap
    res_bytes = preflight_upload_batch(
        [RawUploadFile("ok.csv", b"a\n1\n")],
        existing_count=1,
        existing_bytes=MAX_TOTAL_UPLOAD_BYTES,
    )
    assert res_bytes.batch_error is not None
    assert res_bytes.accepted == []
