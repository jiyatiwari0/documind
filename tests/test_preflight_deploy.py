"""Tests for deployment preflight checker, backend verification script, and permanent index builder."""

from __future__ import annotations

from pathlib import Path

from scripts.build_permanent_index import build_permanent_index
from scripts.inspect_financial_pages import inspect_pdf_financial_pages
from scripts.preflight_deploy import run_preflight
from scripts.verify_backend import run_verification


def test_preflight_passes_in_repo_root() -> None:
    passed, messages, _ = run_preflight(Path(__file__).resolve().parent.parent)
    assert passed is True, "\n".join(messages)


def test_backend_verification_script_runs_offline(tmp_path) -> None:
    report = run_verification(report_dir=tmp_path)
    assert report["assertions_passed"] == 14
    assert report["assertions_total"] == 14
    assert (tmp_path / "backend_verification.json").exists()
    assert (tmp_path / "backend_verification.md").exists()


def test_build_permanent_index_and_inspect_pages(tmp_path, make_pdf) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf_bytes = make_pdf(
        [
            [
                "TCS Integrated Annual Report 2024-25",
                "Consolidated Statement of Profit and Loss (₹ in crore)",
                "Year ended March 31, 2025   March 31, 2024",
                "Revenue from operations   2,55,324   2,40,893",
            ]
        ]
    )
    pdf_path = pdf_dir / "tcs-annual-report-2024-25.pdf"
    pdf_path.write_bytes(pdf_bytes)

    db_path = tmp_path / "permanent_index.db"
    stats1 = build_permanent_index(pdf_dir, db_path)
    assert stats1["indexed"] == 1
    assert stats1["skipped"] == 0

    # Second run skips unchanged SHA-256
    stats2 = build_permanent_index(pdf_dir, db_path)
    assert stats2["indexed"] == 0
    assert stats2["skipped"] == 1

    inspected = inspect_pdf_financial_pages(pdf_path)
    assert len(inspected) == 1
    assert inspected[0]["metrics"]["revenue"]["2024-25"] == 255324.0
