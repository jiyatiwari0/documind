"""Pre-call fiscal checks, post-generation safety gates, citation enforcement, and error sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from src.deterministic import CitationSource
from src.metadata import (
    FiscalPeriod,
    extract_fiscal_start_years,
    infer_reporting_year_from_filename,
)
from src.storage import StoredDocument

FORECAST_KEYWORDS = (
    "forecast",
    "forecasts",
    "forecasted",
    "projection",
    "projections",
    "projected",
    "estimate",
    "estimates",
    "estimated",
    "guidance",
    "outlook",
    "predict",
    "prediction",
)

ABSTENTION_PATTERNS = (
    r"\bcannot\b",
    r"\bcan't\b",
    r"\bunable\s+to\b",
    r"\bno\s+(?:data|information|evidence|records?|figures?)\b",
    r"\bnot\s+(?:available|provided|found|mentioned|disclosed|present|covered|included|reported)\b",
    r"\binsufficient\s+(?:data|information|evidence)\b",
    r"\bdoes\s+not\s+(?:contain|include|mention|cover|provide|disclose)\b",
    r"\bdo\s+not\s+(?:contain|include|mention|cover|provide|disclose)\b",
    r"\babstain\b",
)


@dataclass
class SafetyVerificationResult:
    """Result of running post-generation verification gates on LLM text."""

    passed: bool
    answer: str
    sources: list[CitationSource] = field(default_factory=list)
    rejection_reason: str | None = None


def check_fiscal_availability(
    question: str,
    authorized_docs: Sequence[StoredDocument],
) -> str | None:
    """Return a refusal message if all docs have identifiable years excluding requested years."""
    req_years = extract_fiscal_start_years(question)
    if not req_years or not authorized_docs:
        return None

    doc_years: set[int] = set()
    for doc in authorized_docs:
        if doc.source_type != "pdf":
            # CSVs can contain arbitrary time ranges not encoded in filename
            return None
        fy = doc.fiscal_year or infer_reporting_year_from_filename(doc.filename)
        yrs = extract_fiscal_start_years(fy)
        if not yrs:
            # At least one PDF has no identifiable reporting year -> let retrieval decide
            return None
        doc_years.update(yrs)

    if not doc_years:
        return None

    # Annual reports also carry comparative prior-year P&L figures (y - 1)
    # Only refuse immediately when none of the requested years match any identifiable report year
    if not any(y in doc_years for y in req_years):
        # Allow immediate prior comparative year if single prior year exists (e.g. 2021-22 in 2022-23 report)
        # Wait: if all requested years are strictly outside [min-1, max] or completely unrepresented
        # Wait: let's strictly check if requested years are not in doc_years
        available = ", ".join(FiscalPeriod(y).range_label for y in sorted(doc_years))
        requested = ", ".join(FiscalPeriod(y).range_label for y in sorted(req_years))
        return (
            f"The selected documents only cover reporting period(s) **{available}** and do not "
            f"include a report for **{requested}**, so I cannot answer that from the available documents."
        )

    return None


def detect_contradictory_fiscal_labels(text: str) -> str | None:
    """Detect mismatched fiscal labels such as '2025-26 (FY2025)' or 'FY25 (2025-26)'."""
    if not text:
        return None

    # Pattern A: 2025-26 (FY2025) / 2025-26 (FY25)
    for m in re.finditer(
        r"\b(20\d{2})\s*[-–]\s*(\d{2,4})\s*\(\s*fy\s*[-:\s]*(\d{2,4})\s*\)",
        text,
        re.I,
    ):
        start_yr = int(m.group(1))
        end_raw = m.group(2)
        end_yr = int(end_raw) if len(end_raw) == 4 else 2000 + int(end_raw)
        if end_yr != start_yr + 1:
            continue
        fy_raw = m.group(3)
        fy_yr = int(fy_raw) if len(fy_raw) == 4 else 2000 + int(fy_raw)
        if fy_yr != end_yr:
            return f"Contradictory fiscal label detected: '{m.group(0)}'."

    # Pattern B: FY2025 (2025-26)
    for m in re.finditer(
        r"\bfy\s*[-:\s]*(\d{2,4})\s*\(\s*(20\d{2})\s*[-–]\s*(\d{2,4})\s*\)",
        text,
        re.I,
    ):
        fy_raw = m.group(1)
        fy_yr = int(fy_raw) if len(fy_raw) == 4 else 2000 + int(fy_raw)
        start_yr = int(m.group(2))
        end_raw = m.group(3)
        end_yr = int(end_raw) if len(end_raw) == 4 else 2000 + int(end_raw)
        if end_yr == start_yr + 1 and fy_yr != end_yr:
            return f"Contradictory fiscal label detected: '{m.group(0)}'."

    # Pattern C: 2025-26 (year ended March 31, 2025)
    for m in re.finditer(
        r"\b(20\d{2})\s*[-–]\s*(\d{2,4})\s*\([^)]*march\s+31[,\s]+(20\d{2})[^)]*\)",
        text,
        re.I,
    ):
        start_yr = int(m.group(1))
        end_raw = m.group(2)
        end_yr = int(end_raw) if len(end_raw) == 4 else 2000 + int(end_raw)
        march_yr = int(m.group(3))
        if end_yr == start_yr + 1 and march_yr != end_yr:
            return f"Contradictory fiscal date label detected: '{m.group(0)}'."

    return None


def detect_unsupported_future_years(
    text: str,
    question: str,
    authorized_docs: Sequence[StoredDocument],
) -> int | None:
    """Return the first unsupported future fiscal start year in text, or None."""
    q_low = (question or "").lower()
    if any(re.search(rf"\b{kw}\b", q_low) for kw in FORECAST_KEYWORDS):
        return None

    pdf_docs = [d for d in authorized_docs if d.source_type == "pdf"]
    if not pdf_docs:
        return None

    identifiable_years: list[int] = []
    for doc in pdf_docs:
        fy = doc.fiscal_year or infer_reporting_year_from_filename(doc.filename)
        yrs = extract_fiscal_start_years(fy)
        identifiable_years.extend(yrs)

    if not identifiable_years:
        return None
    max_start_year = max(identifiable_years)

    # Only scan non-abstention statements / lines for unsupported future fiscal figures
    answer_years = extract_fiscal_start_years(text)
    for yr in answer_years:
        if yr > max_start_year:
            return yr
    return None


def normalize_citations(text: str) -> str:
    """Normalize full-width, spaced, comma-joined, or bare citation tags to [S#]."""
    if not text:
        return ""

    # Full-width brackets 【S1】 -> [S1]
    out = re.sub(r"【\s*([Ss]\s*\d+)\s*】", lambda m: f"[{m.group(1).upper().replace(' ', '')}]", text)

    # Expand comma-separated brackets like [S1, S2] or [s1, s2] -> [S1] [S2]
    def _expand_bracket(match: re.Match[str]) -> str:
        inner = match.group(1)
        parts = [p.strip() for p in inner.split(",")]
        if parts and all(re.fullmatch(r"[Ss]\s*\d+", p) for p in parts):
            return " ".join(f"[{re.sub(r'\s+', '', p).upper()}]" for p in parts)
        return match.group(0)

    out = re.sub(r"\[\s*([^\[\]]+?)\s*\]", _expand_bracket, out)

    # Spaced single brackets [ s1 ] -> [S1]
    out = re.sub(r"\[\s*[Ss]\s*(\d+)\s*\]", r"[S\1]", out)

    # Bare S1 tokens (e.g., "revenue was X S1." or "(S1)") -> [S1]
    out = re.sub(
        r"(?<!\[)\b[Ss](\d+)\b(?!\])",
        r"[S\1]",
        out,
    )
    return out


def extract_cited_ids(text: str) -> list[str]:
    """Return ordered unique citation IDs (e.g. ['S1', 'S2']) present in text."""
    seen: list[str] = []
    for m in re.finditer(r"\[(S\d+)\]", text):
        sid = m.group(1)
        if sid not in seen:
            seen.append(sid)
    return seen


def is_abstention_text(text: str) -> bool:
    """Return True if the response clearly abstains or declines due to missing data."""
    lowered = (text or "").lower()
    return any(re.search(pat, lowered) for pat in ABSTENTION_PATTERNS)


def verify_and_finalize_response(
    raw_answer: str,
    *,
    question: str,
    sources: Sequence[CitationSource],
    authorized_docs: Sequence[StoredDocument],
) -> SafetyVerificationResult:
    """Run all post-generation safety gates and filter displayed sources to cited ones."""
    normalized = normalize_citations(raw_answer).strip()
    if not normalized:
        return SafetyVerificationResult(
            passed=False,
            answer="I could not generate a grounded answer from the retrieved evidence.",
            sources=[],
            rejection_reason="empty_response",
        )

    # 1. Contradictory fiscal label rejection
    contradiction = detect_contradictory_fiscal_labels(normalized)
    if contradiction:
        return SafetyVerificationResult(
            passed=False,
            answer=(
                "The generated answer was withheld because it contained contradictory "
                "fiscal period labels. Please rephrase your question with a specific fiscal year."
            ),
            sources=[],
            rejection_reason=contradiction,
        )

    # 2. Unsupported future-year rejection
    future_yr = detect_unsupported_future_years(normalized, question, authorized_docs)
    if future_yr is not None and not is_abstention_text(normalized):
        future_label = FiscalPeriod(future_yr).range_label
        return SafetyVerificationResult(
            passed=False,
            answer=(
                f"The generated response was withheld because it referenced **{future_label}**, "
                "which exceeds the latest reporting period available in the selected documents."
            ),
            sources=[],
            rejection_reason=f"unsupported_future_year:{future_label}",
        )

    # 3. Citation validation & enforcement
    valid_ids = {s.source_id for s in sources}
    cited_ids = extract_cited_ids(normalized)

    invalid_ids = [cid for cid in cited_ids if cid not in valid_ids]
    if invalid_ids:
        return SafetyVerificationResult(
            passed=False,
            answer=(
                "The generated answer was withheld because it referenced unverified "
                "citation identifiers not present in the retrieved evidence."
            ),
            sources=[],
            rejection_reason=f"invalid_citations:{','.join(invalid_ids)}",
        )

    if not cited_ids and not is_abstention_text(normalized):
        return SafetyVerificationResult(
            passed=False,
            answer=(
                "I could not produce a verifiably cited answer from the retrieved passages. "
                "Try narrowing your question or selecting a specific company report."
            ),
            sources=[],
            rejection_reason="missing_citations_in_non_refusal",
        )

    source_lookup = {s.source_id: s for s in sources}
    used_sources = [source_lookup[cid] for cid in cited_ids if cid in source_lookup]

    return SafetyVerificationResult(
        passed=True,
        answer=normalized,
        sources=used_sources,
    )


def sanitize_llm_error(exc: Exception) -> str:
    """Map API/network/auth exceptions to safe, non-technical user messages."""
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()

    if "missing" in msg and "api" in msg and "key" in msg:
        return (
            "Groq API key is not configured. Add `GROQ_API_KEY` to your environment, "
            "`.env`, or Streamlit secrets."
        )
    if "429" in msg or "rate" in msg and "limit" in msg or "ratelimit" in cls_name:
        return (
            "The AI provider rate limit was temporarily reached (HTTP 429). "
            "Please wait a few seconds and try again."
        )
    if "401" in msg or "403" in msg or "auth" in cls_name or "invalid api key" in msg:
        return (
            "Authentication with the Groq API failed. Please verify your `GROQ_API_KEY` configuration."
        )
    if "timeout" in msg or "timed out" in msg or "timeout" in cls_name:
        return "The request to the AI provider timed out. Please try again."
    if any(w in msg or w in cls_name for w in ("connection", "connect", "dns", "network", "unreachable")):
        return "Unable to reach the AI provider due to a network connection error. Please try again."
    return "An unexpected error occurred while generating the response. Please try again."
