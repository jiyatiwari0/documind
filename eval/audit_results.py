"""Read-only citation audit and deterministic rescoring tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.scoring import compute_category_averages, score_benchmark_row
from src.response_safety import extract_cited_ids

KNOWN_MANUAL_REVIEW_NOTES: dict[str, str] = {
    "Q12": "Verify constant-currency growth percentage matches MD&A exact wording.",
    "Q21": "Verify segment table includes BFSI as leading revenue vertical.",
}


def audit_saved_results(results_json_path: Path) -> dict[str, Any]:
    """Inspect saved evaluation JSON read-only without modifying source data."""
    payload = json.loads(results_json_path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    findings: list[dict[str, Any]] = []

    for row in rows:
        qid = row.get("id", "")
        answer = row.get("answer", "")
        cited = extract_cited_ids(answer)
        recorded = list(row.get("recorded_source_ids", []))
        retrieved = list(row.get("retrieved_filenames", []))
        recorded_files = [s.get("filename", "") for s in row.get("sources", [])]

        unrecorded_cites = [c for c in cited if c not in recorded]
        unretrieved_files = [
            f for f in recorded_files if retrieved and f not in retrieved
        ]
        note = KNOWN_MANUAL_REVIEW_NOTES.get(qid)

        if unrecorded_cites or unretrieved_files or note:
            findings.append(
                {
                    "id": qid,
                    "unrecorded_citations": unrecorded_cites,
                    "unretrieved_source_files": unretrieved_files,
                    "manual_review_note": note,
                }
            )

    return {
        "total_rows": len(rows),
        "finding_count": len(findings),
        "findings": findings,
    }


def rescore_saved_results(
    source_json_path: Path,
    dest_dir: Path,
) -> dict[str, Any]:
    """Deterministically recompute abstention & citation validity into a fresh directory."""
    payload = json.loads(source_json_path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    rescored_rows: list[dict[str, Any]] = []

    for row in rows:
        updated = dict(row)
        if updated.get("status") == "completed" and updated.get("handler") != "retrieval_only":
            metrics = score_benchmark_row(
                question_meta={
                    "answerable": updated.get("answerable", True),
                    "expected_docs": updated.get("expected_docs", []),
                    "expected_numbers": updated.get("expected_numbers", []),
                },
                answer=updated.get("answer", ""),
                retrieved_filenames=updated.get("retrieved_filenames", []),
                recorded_source_ids=updated.get("recorded_source_ids", []),
            )
            updated["abstained"] = metrics["abstained"]
            updated["abstention_correct"] = metrics["abstention_correct"]
            updated["citation_valid"] = metrics["citation_valid"]
            updated["cited_ids"] = metrics["cited_ids"]
        rescored_rows.append(updated)

    dest_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "summary": compute_category_averages(rescored_rows),
        "rows": rescored_rows,
    }
    (dest_dir / "rescored_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit or rescore saved evaluation outputs.")
    parser.add_argument("mode", choices=["audit", "rescore"])
    parser.add_argument("input_json", type=Path)
    parser.add_argument("--dest-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "audit":
        report = audit_saved_results(args.input_json)
        print(json.dumps(report, indent=2))
    else:
        dest = args.dest_dir or (args.input_json.parent / "rescored")
        report = rescore_saved_results(args.input_json, dest)
        print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
