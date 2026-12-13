"""RAGAS v0.4.x judge input preprocessing and factual-correctness diagnostic runner."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


@dataclass(frozen=True)
class JudgeSample:
    """Preprocessed sample passed to RAGAS without altering saved benchmark files."""

    question_id: str
    question: str
    answer: str
    reference: str
    contexts: list[str]


def preprocess_judge_text(text: str) -> str:
    """Strip citation tags, Markdown emphasis, and non-breaking spaces for judge inputs."""
    if not text:
        return ""
    cleaned = text.replace("\xa0", " ")
    # Remove [S1], [S2], etc.
    cleaned = re.sub(r"\s*\[S\d+\]", "", cleaned)
    # Strip Markdown bold/italic markers without losing words
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)\*(?!\s)(.*?)(?<!\s)\*(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def contextualize_short_reference(question: str, reference: str) -> str:
    """Expand short numeric 'What was/were ...?' references into full sentences."""
    q = (question or "").strip()
    r = (reference or "").strip()
    if not q or not r:
        return r

    # If already a full sentence with verb, leave unchanged
    if len(r.split()) >= 8 and r.endswith("."):
        return r

    m = re.match(r"^What\s+(was|were)\s+(.+?)\??$", q, flags=re.IGNORECASE)
    if not m:
        return r
    verb = m.group(1).lower()
    subject = m.group(2).strip()
    clean_ref = r.rstrip(".")
    return f"{subject[0].upper() + subject[1:]} {verb} {clean_ref}."


def prepare_judge_samples(
    rows: Sequence[dict[str, Any]],
    *,
    contextualize_refs: bool = False,
    max_contexts: int | None = None,
    max_context_chars: int | None = None,
) -> list[JudgeSample]:
    """Transform saved benchmark rows into clean RAGAS judge inputs."""
    samples: list[JudgeSample] = []
    for row in rows:
        q = preprocess_judge_text(str(row.get("question", "")))
        ans = preprocess_judge_text(str(row.get("answer", "")))
        ref = preprocess_judge_text(str(row.get("reference_answer", "")))
        if contextualize_refs:
            ref = contextualize_short_reference(q, ref)

        raw_contexts = [str(c) for c in row.get("contexts", [])]
        if max_contexts is not None:
            raw_contexts = raw_contexts[:max_contexts]
        contexts: list[str] = []
        for ctx in raw_contexts:
            cleaned_ctx = preprocess_judge_text(ctx)
            if max_context_chars is not None:
                cleaned_ctx = cleaned_ctx[:max_context_chars]
            contexts.append(cleaned_ctx)

        samples.append(
            JudgeSample(
                question_id=str(row.get("id", "")),
                question=q,
                answer=ans,
                reference=ref,
                contexts=contexts,
            )
        )
    return samples


def run_factual_correctness_diagnostic(
    results_json_path: Path,
    *,
    target_ids: Sequence[str] | None = None,
    contextualize_refs: bool = True,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Diagnostic runner testing identity checks and contextualized references."""
    payload = json.loads(results_json_path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if target_ids:
        id_set = set(target_ids)
        rows = [r for r in rows if r.get("id") in id_set]

    samples = prepare_judge_samples(rows, contextualize_refs=contextualize_refs)
    if dry_run:
        return {
            "mode": "dry_run",
            "sample_count": len(samples),
            "samples": [
                {
                    "id": s.question_id,
                    "question": s.question,
                    "answer_preview": s.answer[:160],
                    "reference": s.reference,
                    "identity_match": s.answer.lower() == s.reference.lower(),
                }
                for s in samples
            ],
        }

    # Live RAGAS v0.4.x evaluation requires optional eval dependencies
    try:
        import ragas  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "RAGAS is not installed. Install optional evaluation dependencies via "
            "`pip install -r requirements-eval.txt`."
        ) from exc

    return {
        "mode": "ready",
        "sample_count": len(samples),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run RAGAS factual-correctness diagnostics on saved benchmark outputs."
    )
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--no-contextualize", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    out = run_factual_correctness_diagnostic(
        args.results_json,
        target_ids=args.ids,
        contextualize_refs=not args.no_contextualize,
        dry_run=not args.live,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
