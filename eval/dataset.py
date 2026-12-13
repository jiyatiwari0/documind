"""Benchmark dataset loader and JSON/CSV parity verifier."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_JSON_PATH = EVAL_DIR / "benchmark_questions.json"
DEFAULT_CSV_PATH = EVAL_DIR / "benchmark_questions.csv"

EXPECTED_CATEGORY_COUNTS = {
    "Factual": 8,
    "Numerical": 5,
    "Comparison": 7,
    "Analysis": 8,
    "Summary": 2,
    "Unanswerable": 5,
}


@dataclass(frozen=True)
class BenchmarkQuestion:
    """Single immutable benchmark item."""

    id: str
    category: str
    question: str
    reference_answer: str
    expected_docs: tuple[str, ...]
    expected_numbers: tuple[str, ...]
    answerable: bool


def load_json_benchmark(path: Path = DEFAULT_JSON_PATH) -> list[BenchmarkQuestion]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        BenchmarkQuestion(
            id=str(item["id"]),
            category=str(item["category"]),
            question=str(item["question"]),
            reference_answer=str(item["reference_answer"]),
            expected_docs=tuple(item.get("expected_docs", [])),
            expected_numbers=tuple(str(n) for n in item.get("expected_numbers", [])),
            answerable=bool(item.get("answerable", True)),
        )
        for item in raw
    ]


def load_csv_benchmark(path: Path = DEFAULT_CSV_PATH) -> list[BenchmarkQuestion]:
    items: list[BenchmarkQuestion] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            exp_docs = tuple(
                d.strip() for d in (row.get("expected_docs") or "").split("|") if d.strip()
            )
            exp_nums = tuple(
                n.strip() for n in (row.get("expected_numbers") or "").split("|") if n.strip()
            )
            ans_str = (row.get("answerable") or "true").strip().lower()
            items.append(
                BenchmarkQuestion(
                    id=str(row["id"]),
                    category=str(row["category"]),
                    question=str(row["question"]),
                    reference_answer=str(row["reference_answer"]),
                    expected_docs=exp_docs,
                    expected_numbers=exp_nums,
                    answerable=ans_str in ("true", "1", "yes"),
                )
            )
    return items


def verify_benchmark_parity(
    json_path: Path = DEFAULT_JSON_PATH,
    csv_path: Path = DEFAULT_CSV_PATH,
) -> list[BenchmarkQuestion]:
    """Verify JSON and CSV datasets are identical and match expected 35-question schema."""
    json_items = load_json_benchmark(json_path)
    csv_items = load_csv_benchmark(csv_path)

    if len(json_items) != 35:
        raise ValueError(f"Expected 35 benchmark questions in JSON, got {len(json_items)}.")
    if json_items != csv_items:
        raise ValueError("Benchmark JSON and CSV files are out of parity.")

    counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    for item in json_items:
        if item.id in seen_ids:
            raise ValueError(f"Duplicate benchmark ID: {item.id}")
        seen_ids.add(item.id)
        counts[item.category] = counts.get(item.category, 0) + 1

    if counts != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(
            f"Category counts mismatch: got {counts}, expected {EXPECTED_CATEGORY_COUNTS}."
        )
    return json_items
