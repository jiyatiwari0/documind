"""Deterministic evaluation heuristics and non-imputing category aggregations."""

from __future__ import annotations

import re
from typing import Any, Sequence

from src.response_safety import extract_cited_ids, is_abstention_text


def compute_doc_coverage(
    expected_docs: Sequence[str],
    retrieved_filenames: Sequence[str],
) -> float | None:
    """Fraction of expected filenames found in top-k retrieved filenames."""
    if not expected_docs:
        return None
    retrieved_lower = {f.lower() for f in retrieved_filenames}
    hits = sum(1 for exp in expected_docs if exp.lower() in retrieved_lower)
    return hits / len(expected_docs)


def _normalize_numeric_tokens(text: str) -> set[str]:
    """Extract numeric tokens stripped of Indian/Western commas for comparison."""
    cleaned: set[str] = set()
    for m in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", text or ""):
        cleaned.add(m.group(0).replace(",", ""))
    return cleaned


def compute_numeric_coverage(
    expected_numbers: Sequence[str],
    answer: str,
) -> float | None:
    """Fraction of expected numbers present in answer (handling Indian comma grouping)."""
    if not expected_numbers:
        return None
    found_nums = _normalize_numeric_tokens(answer)
    hits = sum(1 for exp in expected_numbers if exp.replace(",", "") in found_nums)
    return hits / len(expected_numbers)


def compute_citation_validity(
    answer: str,
    recorded_source_ids: Sequence[str],
) -> bool:
    """Verify every bracketed [S#] citation in answer exists in recorded sources."""
    cited = extract_cited_ids(answer)
    if not cited:
        # Abstentions without citations are valid; non-abstentions require citations
        return is_abstention_text(answer)
    valid_set = set(recorded_source_ids)
    return all(cid in valid_set for cid in cited)


def score_benchmark_row(
    *,
    question_meta: dict[str, Any],
    answer: str,
    retrieved_filenames: Sequence[str],
    recorded_source_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute deterministic heuristic scores for a single benchmark row."""
    abstained = is_abstention_text(answer)
    answerable = bool(question_meta.get("answerable", True))
    doc_cov = compute_doc_coverage(
        question_meta.get("expected_docs", []), retrieved_filenames
    )
    num_cov = compute_numeric_coverage(
        question_meta.get("expected_numbers", []), answer
    )
    cite_valid = compute_citation_validity(answer, recorded_source_ids)
    abstention_correct = (abstained == (not answerable))

    return {
        "abstained": abstained,
        "abstention_correct": abstention_correct,
        "doc_coverage": doc_cov,
        "numeric_coverage": num_cov,
        "citation_valid": cite_valid,
        "cited_ids": extract_cited_ids(answer),
    }


def compute_category_averages(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute averages strictly over completed rows without imputing missing entries."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") != "completed":
            continue
        cat = str(row.get("category", "Unknown"))
        by_cat.setdefault(cat, []).append(row)

    summary: dict[str, dict[str, Any]] = {}
    for cat, items in by_cat.items():
        n = len(items)
        doc_vals = [r["doc_coverage"] for r in items if r.get("doc_coverage") is not None]
        num_vals = [r["numeric_coverage"] for r in items if r.get("numeric_coverage") is not None]
        cite_vals = [1.0 if r.get("citation_valid") else 0.0 for r in items if r.get("citation_valid") is not None]
        abs_vals = [1.0 if r.get("abstention_correct") else 0.0 for r in items if r.get("abstention_correct") is not None]

        summary[cat] = {
            "completed_count": n,
            "avg_doc_coverage": round(sum(doc_vals) / len(doc_vals), 4) if doc_vals else None,
            "avg_numeric_coverage": round(sum(num_vals) / len(num_vals), 4) if num_vals else None,
            "citation_validity_rate": round(sum(cite_vals) / len(cite_vals), 4) if cite_vals else None,
            "abstention_accuracy": round(sum(abs_vals) / len(abs_vals), 4) if abs_vals else None,
        }
    return summary
