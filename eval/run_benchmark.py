"""Benchmark runner over the permanent TCS corpus with checkpointing and 429 fail-fast."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from eval.dataset import verify_benchmark_parity
from eval.scoring import compute_category_averages, score_benchmark_row
from src.config import PERMANENT_DB_PATH
from src.pipeline import answer_question
from src.retrieval import retrieve_relevant_chunks
from src.storage import SessionStore, open_permanent_db


def _write_reports(rows: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = compute_category_averages(rows)
    payload = {"summary": summary, "rows": rows}
    (out_dir / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_fields = [
        "id",
        "category",
        "answerable",
        "status",
        "handler",
        "abstained",
        "abstention_correct",
        "doc_coverage",
        "numeric_coverage",
        "citation_valid",
        "question",
        "answer",
        "retrieved_filenames",
        "recorded_source_ids",
    ]
    with (out_dir / "benchmark_results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in rows:
            flat = {k: r.get(k, "") for k in csv_fields}
            flat["retrieved_filenames"] = "|".join(r.get("retrieved_filenames", []))
            flat["recorded_source_ids"] = "|".join(r.get("recorded_source_ids", []))
            writer.writerow(flat)

    md_lines = [
        "# ReportLens Benchmark Results",
        "",
        f"Completed questions: **{sum(1 for r in rows if r.get('status') == 'completed')}/{len(rows)}**",
        "",
        "| Category | Completed | Doc Coverage | Numeric Coverage | Citation Valid | Abstention Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, stats in summary.items():
        md_lines.append(
            f"| {cat} | {stats['completed_count']} | "
            f"{stats['avg_doc_coverage'] if stats['avg_doc_coverage'] is not None else 'N/A'} | "
            f"{stats['avg_numeric_coverage'] if stats['avg_numeric_coverage'] is not None else 'N/A'} | "
            f"{stats['citation_validity_rate'] if stats['citation_validity_rate'] is not None else 'N/A'} | "
            f"{stats['abstention_accuracy'] if stats['abstention_accuracy'] is not None else 'N/A'} |"
        )
    (out_dir / "benchmark_results.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )


def run_benchmark(
    *,
    out_dir: Path,
    retrieval_only: bool = False,
    limit: int | None = None,
    target_ids: set[str] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run benchmark strictly over the permanent TCS database (no competitor uploads)."""
    questions = verify_benchmark_parity()
    perm_store = open_permanent_db(PERMANENT_DB_PATH)
    if perm_store is None:
        raise FileNotFoundError(
            f"Permanent TCS database not found at {PERMANENT_DB_PATH}."
        )
    perm_docs = perm_store.list_documents()
    if any(d.company and d.company != "TCS" for d in perm_docs):
        perm_store.close()
        raise RuntimeError(
            "Permanent database must only contain TCS reports during benchmark evaluation."
        )

    # Enforce empty session store (no competitor uploads)
    empty_session = SessionStore()

    results_map: dict[str, dict[str, Any]] = {}
    ckpt_file = out_dir / "benchmark_results.json"
    if resume and ckpt_file.exists():
        loaded = json.loads(ckpt_file.read_text(encoding="utf-8"))
        for row in loaded.get("rows", []):
            results_map[row["id"]] = row

    processed = 0
    try:
        for item in questions:
            if target_ids and item.id not in target_ids:
                continue
            if (
                resume
                and not target_ids
                and item.id in results_map
                and results_map[item.id].get("status") == "completed"
            ):
                continue
            if limit is not None and processed >= limit:
                break

            hits = retrieve_relevant_chunks(
                item.question,
                authorized_docs=perm_docs,
                permanent_store=perm_store,
                session_store=None,
            )
            retrieved_files = [h.chunk.filename for h in hits]

            if retrieval_only:
                row = {
                    "id": item.id,
                    "category": item.category,
                    "answerable": item.answerable,
                    "status": "completed",
                    "handler": "retrieval_only",
                    "question": item.question,
                    "reference_answer": item.reference_answer,
                    "answer": "",
                    "retrieved_filenames": retrieved_files,
                    "recorded_source_ids": [],
                    "sources": [],
                    "doc_coverage": (
                        sum(1 for d in item.expected_docs if d.lower() in {f.lower() for f in retrieved_files})
                        / len(item.expected_docs)
                        if item.expected_docs
                        else None
                    ),
                    "numeric_coverage": None,
                    "citation_valid": None,
                    "abstention_correct": None,
                }
            else:
                res = answer_question(
                    item.question,
                    permanent_store=perm_store,
                    session_store=empty_session,
                    tier_filter="permanent",
                )
                # Fail fast on HTTP 429 after saving prior checkpoint
                if res.error and "429" in res.error:
                    _write_reports(list(results_map.values()), out_dir)
                    raise RuntimeError(f"Rate limit hit on {item.id}; checkpoint saved.")

                source_ids = [s.source_id for s in res.sources]
                metrics = score_benchmark_row(
                    question_meta={
                        "answerable": item.answerable,
                        "expected_docs": list(item.expected_docs),
                        "expected_numbers": list(item.expected_numbers),
                    },
                    answer=res.answer,
                    retrieved_filenames=retrieved_files,
                    recorded_source_ids=source_ids,
                )
                row = {
                    "id": item.id,
                    "category": item.category,
                    "answerable": item.answerable,
                    "status": "completed",
                    "handler": res.handler,
                    "question": item.question,
                    "reference_answer": item.reference_answer,
                    "answer": res.answer,
                    "retrieved_filenames": retrieved_files,
                    "recorded_source_ids": source_ids,
                    "sources": [
                        {
                            "source_id": s.source_id,
                            "filename": s.filename,
                            "location": s.location,
                        }
                        for s in res.sources
                    ],
                    **metrics,
                }

            results_map[item.id] = row
            ordered_rows = [
                results_map[q.id] for q in questions if q.id in results_map
            ]
            _write_reports(ordered_rows, out_dir)
            processed += 1
    finally:
        perm_store.close()
        empty_session.close()

    final_rows = [results_map[q.id] for q in questions if q.id in results_map]
    return {"summary": compute_category_averages(final_rows), "rows": final_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ReportLens 35-question TCS benchmark.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BASE_DIR / "eval" / "outputs",
        help="Directory for JSON/CSV/Markdown benchmark reports.",
    )
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    result = run_benchmark(
        out_dir=args.out_dir,
        retrieval_only=args.retrieval_only,
        limit=args.limit,
        target_ids=set(args.ids) if args.ids else None,
        resume=not args.no_resume,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
