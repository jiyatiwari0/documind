"""Tests for benchmark parity, deterministic scoring, audit, and rescoring tools."""

from __future__ import annotations

import json

from eval.audit_results import audit_saved_results, rescore_saved_results
from eval.dataset import verify_benchmark_parity
from eval.scoring import compute_category_averages, score_benchmark_row


def test_benchmark_json_csv_parity_and_35_question_counts() -> None:
    items = verify_benchmark_parity()
    assert len(items) == 35
    unanswerable = [i for i in items if not i.answerable]
    assert len(unanswerable) == 5
    assert any("Infosys" in i.question for i in unanswerable)


def test_deterministic_scoring_indian_commas_and_non_imputing_averages() -> None:
    scored = score_benchmark_row(
        question_meta={
            "answerable": True,
            "expected_docs": ["tcs-annual-report-2023-24.pdf"],
            "expected_numbers": ["240893"],
        },
        answer="TCS revenue was ₹2,40,893 crore [S1].",
        retrieved_filenames=["tcs-annual-report-2023-24.pdf"],
        recorded_source_ids=["S1"],
    )
    assert scored["doc_coverage"] == 1.0
    assert scored["numeric_coverage"] == 1.0
    assert scored["citation_valid"] is True
    assert scored["abstention_correct"] is True

    # Category averages ignore incomplete rows without imputing zeros
    rows = [
        {
            "category": "Numerical",
            "status": "completed",
            "doc_coverage": 1.0,
            "numeric_coverage": 1.0,
            "citation_valid": True,
            "abstention_correct": True,
        },
        {
            "category": "Numerical",
            "status": "pending",
            "doc_coverage": None,
            "numeric_coverage": None,
            "citation_valid": None,
            "abstention_correct": None,
        },
    ]
    summary = compute_category_averages(rows)
    assert summary["Numerical"]["completed_count"] == 1
    assert summary["Numerical"]["avg_numeric_coverage"] == 1.0


def test_audit_and_rescore_preserve_source_and_write_fresh_dir(tmp_path) -> None:
    src_file = tmp_path / "results.json"
    original = {
        "rows": [
            {
                "id": "Q09",
                "category": "Numerical",
                "answerable": True,
                "status": "completed",
                "handler": "llm",
                "answer": "Revenue was ₹2,40,893 crore [S1] [S9].",
                "retrieved_filenames": ["tcs-annual-report-2023-24.pdf"],
                "recorded_source_ids": ["S1"],
                "sources": [{"source_id": "S1", "filename": "tcs-annual-report-2023-24.pdf"}],
            }
        ]
    }
    src_file.write_text(json.dumps(original), encoding="utf-8")
    before_bytes = src_file.read_bytes()

    audit = audit_saved_results(src_file)
    assert audit["finding_count"] == 1
    assert audit["findings"][0]["unrecorded_citations"] == ["S9"]
    assert src_file.read_bytes() == before_bytes

    fresh_dir = tmp_path / "rescored_out"
    rescored = rescore_saved_results(src_file, fresh_dir)
    assert (fresh_dir / "rescored_results.json").exists()
    assert rescored["rows"][0]["citation_valid"] is False
    assert src_file.read_bytes() == before_bytes
