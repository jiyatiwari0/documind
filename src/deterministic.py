"""Pre-LLM deterministic handlers for inventory, guards, and verified financial parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from src.metadata import (
    FiscalPeriod,
    extract_fiscal_start_years,
    format_indian_number,
    infer_reporting_year_from_filename,
)
from src.storage import StoredChunk, StoredDocument


@dataclass(frozen=True)
class CitationSource:
    """Grounded citation source linked to a numbered [S#] tag."""

    source_id: str
    filename: str
    location: str
    excerpt: str
    doc_uid: str = ""
    tier: str = ""
    company: str = ""


@dataclass
class DeterministicResult:
    """Response generated deterministically in code without calling an LLM."""

    answer: str
    sources: list[CitationSource] = field(default_factory=list)
    handler_name: str = ""


# ---------------------------------------------------------------------------
# 1. Document Inventory Detection & Formatting
# ---------------------------------------------------------------------------

INVENTORY_ACTION_WORDS = (
    "list",
    "show",
    "display",
    "count",
    "how many",
    "what are",
    "which",
    "available",
    "loaded",
    "indexed",
    "uploaded",
)

INVENTORY_NOUNS = (
    "document",
    "documents",
    "file",
    "files",
    "report",
    "reports",
    "annual report",
    "annual reports",
    "pdf",
    "pdfs",
    "csv",
    "csvs",
    "dataset",
    "datasets",
)

INVENTORY_EXCLUSION_WORDS = (
    "revenue",
    "revenues",
    "profit",
    "profits",
    "expense",
    "expenses",
    "margin",
    "margins",
    "growth",
    "control",
    "controls",
    "risk",
    "risks",
    "dividend",
    "employee",
    "employees",
    "attrition",
    "segment",
    "segments",
    "vertical",
    "verticals",
    "compare",
    "comparison",
    "why",
    "how much",
    "audit",
    "auditor",
    "governance",
    "board",
    "strategy",
    "client",
    "clients",
    "highlight",
    "summarize",
    "summary",
    "say",
    "mention",
    "mentions",
    "state",
    "states",
    "constant currency",
)


def is_document_inventory_question(question: str) -> bool:
    """Detect pure document/report inventory questions without misclassifying analysis."""
    lowered = re.sub(r"[^\w\s-]", " ", (question or "").lower())
    words = set(lowered.split())
    if not words:
        return False

    for excl in INVENTORY_EXCLUSION_WORDS:
        if " " in excl:
            if excl in lowered:
                return False
        elif excl in words:
            return False

    has_noun = any(
        (noun in lowered if " " in noun else noun in words)
        for noun in INVENTORY_NOUNS
    )
    if not has_noun:
        return False

    has_action = any(
        (act in lowered if " " in act else act in words)
        for act in INVENTORY_ACTION_WORDS
    )
    return has_action


def _safe_code_span(text: str) -> str:
    """Wrap filename in a Markdown code span safely even if it contains backticks."""
    cleaned = text.replace("\n", " ").replace("\r", " ")
    if "`" not in cleaned:
        return f"`{cleaned}`"
    return f"`` {cleaned} ``"


def handle_document_inventory(
    question: str,
    docs_in_scope: Sequence[StoredDocument],
) -> DeterministicResult:
    """Return formatted inventory of PDF annual reports or all documents in scope."""
    lowered = question.lower()
    pdf_only = ("annual report" in lowered or "pdf" in lowered) and not any(
        w in lowered for w in ("document", "file", "csv", "dataset", "upload")
    )
    filtered = [
        d for d in docs_in_scope if (not pdf_only or d.source_type == "pdf")
    ]

    if not filtered:
        noun = "annual reports" if pdf_only else "documents"
        return DeterministicResult(
            answer=f"No {noun} are currently available in the selected scope.",
            handler_name="inventory",
        )

    perm = [d for d in filtered if d.tier == "permanent"]
    sess = [d for d in filtered if d.tier == "session"]

    lines: list[str] = []
    if pdf_only:
        lines.append(f"There are **{len(filtered)}** PDF annual report(s) in scope:")
    else:
        lines.append(f"There are **{len(filtered)}** document(s) in scope:")

    if perm:
        lines.append("\n**Permanent Knowledge Base:**")
        for d in perm:
            fy = f" ({d.fiscal_year})" if d.fiscal_year else ""
            lines.append(
                f"- {_safe_code_span(d.filename)}{fy} — {d.page_count} pages"
            )

    if sess:
        lines.append("\n**Private Session Uploads:**")
        for d in sess:
            if d.source_type == "csv":
                lines.append(
                    f"- {_safe_code_span(d.filename)} (CSV) — {d.row_count:,} rows"
                )
            else:
                fy = f" ({d.fiscal_year})" if d.fiscal_year else ""
                lines.append(
                    f"- {_safe_code_span(d.filename)}{fy} — {d.page_count} pages"
                )

    return DeterministicResult(
        answer="\n".join(lines),
        handler_name="inventory",
    )


# ---------------------------------------------------------------------------
# 2. Calendar-Year vs. Fiscal-Year Guard
# ---------------------------------------------------------------------------

CALENDAR_YEAR_PATTERNS = (
    r"\bcalendar\s+year\b",
    r"\bjan(?:uary)?\s*(?:to|-|–)\s*dec(?:ember)?\b",
    r"\bcy\s*20\d{2}\b",
    r"\bcy\s*\d{2}\b",
)


def handle_calendar_year_guard(
    question: str,
    authorized_docs: Sequence[StoredDocument],
) -> DeterministicResult | None:
    """Decline calendar-year queries when only PDF annual reports (ending March 31) are in scope."""
    lowered = question.lower()
    asks_calendar = any(re.search(pat, lowered) for pat in CALENDAR_YEAR_PATTERNS)
    if not asks_calendar:
        return None

    has_csv = any(d.source_type == "csv" and d.tier == "session" for d in authorized_docs)
    if has_csv:
        return None

    return DeterministicResult(
        answer=(
            "I cannot provide calendar-year (January–December) figures from these annual reports. "
            "The indexed corporate annual reports follow an Indian financial year ending March 31 "
            "(e.g., April 1 to March 31), and no uploaded CSV dataset with monthly or quarterly records is selected."
        ),
        handler_name="calendar_year_guard",
    )


# ---------------------------------------------------------------------------
# 3 & 4. Consolidated P&L Reconstruction & Parsing Helpers
# ---------------------------------------------------------------------------

_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "revenue": (
        "revenue from operations",
        "total revenue from operations",
        "income from operations",
        "total income",
    ),
    "expenses": (
        "total expenses",
    ),
    "profit": (
        "profit for the year",
        "profit after tax",
        "net profit for the year",
        "net profit",
    ),
}


def _detect_requested_metric(question: str) -> str | None:
    lowered = question.lower()
    if any(w in lowered for w in ("revenue", "revenues", "sales", "turnover")):
        return "revenue"
    if any(w in lowered for w in ("profit", "profits", "pat", "net income", "earnings")):
        return "profit"
    if any(w in lowered for w in ("expense", "expenses", "total cost", "costs")):
        return "expenses"
    return None


def _reconstruct_pages_from_chunks(
    chunks: Sequence[StoredChunk],
) -> list[tuple[StoredChunk, str]]:
    """Reconstruct full page text per (doc_id, page_or_row) removing chunk overlap."""
    grouped: dict[tuple[str, int], list[StoredChunk]] = {}
    for ch in chunks:
        if ch.source_type != "pdf":
            continue
        key = (ch.global_doc_id, ch.page_or_row)
        grouped.setdefault(key, []).append(ch)

    pages: list[tuple[StoredChunk, str]] = []
    for _, page_chunks in grouped.items():
        ordered = sorted(page_chunks, key=lambda c: c.chunk_index)
        merged = ordered[0].text
        for nxt in ordered[1:]:
            t = nxt.text
            # Find overlap suffix-prefix match up to 320 chars
            overlap_found = 0
            max_probe = min(len(merged), len(t), 320)
            for k in range(max_probe, 30, -1):
                if merged.endswith(t[:k]):
                    overlap_found = k
                    break
            if overlap_found > 0:
                merged = merged + t[overlap_found:]
            else:
                merged = merged + "\n" + t
        pages.append((ordered[0], merged))
    return pages


def _is_consolidated_pnl_crores(page_text: str) -> bool:
    """Check whether page text represents a Consolidated P&L statement in crores."""
    lower = page_text.lower()
    has_consolidated = "consolidated" in lower and "standalone" not in lower[:400]
    if "standalone" in lower and "consolidated statement of profit" not in lower:
        # Reject purely standalone P&L pages
        if "consolidated" not in lower:
            return False
    has_pnl = (
        "statement of profit and loss" in lower
        or ("revenue from operations" in lower and "profit for the year" in lower)
        or ("revenue from operations" in lower and "total expenses" in lower)
    )
    has_crores = bool(
        re.search(r"(?:₹|rs\.?|inr|\bin)\s*(?:in\s+)?crores?\b|crores\b", lower)
    )
    return has_consolidated and has_pnl and has_crores


def _extract_column_ending_years(header_lines: Sequence[str]) -> list[int]:
    """Extract ordered fiscal ending years from single-line or split multi-line headers.

    Handles both:
    - 'Year ended March 31, 2025   Year ended March 31, 2024'
    - Split multi-line:
        'Year ended' / 'March 31, 2025  March 31, 2024'
      or
        'Year ended March 31,' / '2025    2024'
    """
    joined = "\n".join(header_lines)
    # 1. Explicit range headers like 2024-25  2023-24
    range_matches = re.findall(r"\b(20\d{2})\s*[-–]\s*(\d{2,4})\b", joined)
    if len(range_matches) >= 2:
        years: list[int] = []
        for s_yr, e_raw in range_matches:
            end_yr = int(e_raw) if len(e_raw) == 4 else 2000 + int(e_raw)
            if end_yr == int(s_yr) + 1 and end_yr not in years:
                years.append(end_yr)
        if years:
            return years

    # 2. 'March 31, 2025' style dates across lines
    march_matches = re.findall(r"march\s+31[,\s]+(20\d{2})\b", joined, re.I)
    if march_matches:
        seen: list[int] = []
        for y in march_matches:
            yr = int(y)
            if yr not in seen:
                seen.append(yr)
        if seen:
            return seen

    # 3. Split multi-line 'Year ended March 31,' followed on next line by '2025  2024'
    for idx, line in enumerate(header_lines):
        if re.search(r"year\s+ended|march\s+31|for\s+the\s+year", line, re.I):
            window = " ".join(header_lines[idx : idx + 3])
            yr_tokens = [int(y) for y in re.findall(r"\b(20\d{2})\b", window)]
            if yr_tokens:
                seen = []
                for yr in yr_tokens:
                    if yr not in seen:
                        seen.append(yr)
                return seen

    # 4. FY25 / FY2025 headers
    fy_matches = re.findall(r"\bfy\s*(\d{2,4})\b", joined, re.I)
    if fy_matches:
        seen = []
        for raw in fy_matches:
            yr = int(raw) if len(raw) == 4 else 2000 + int(raw)
            if yr not in seen:
                seen.append(yr)
        return seen

    return []


def _parse_pnl_row_amounts(
    lines: Sequence[str],
    row_idx: int,
    expected_cols: int,
) -> list[float]:
    """Extract numeric amounts from a P&L line item while ignoring note refs and next rows."""
    line = lines[row_idx]
    # Remove the text label prefix before the numbers start
    # Also handle optional wrapped continuation only if current line has no multi-digit amounts
    # Stop before adjacent line items (any line starting with alphabetic words like 'Other income')
    candidate_text = line
    # Remove leading label up to first numeric token or note
    m_label = re.match(r"^[A-Za-z\s(),.&/'-]+?(?=\s+\d|\s*\(|$)", candidate_text)
    if m_label:
        candidate_text = candidate_text[m_label.end() :]

    def _tokenize_amounts(txt: str) -> list[float]:
        # Tokenize potential numbers including parenthesized negatives like (1,234)
        tokens = re.findall(r"\(?\b\d[\d,]*(?:\.\d+)?\)?", txt)
        values: list[float] = []
        for tok in tokens:
            is_neg = tok.startswith("(") and tok.endswith(")")
            clean = tok.strip("()").replace(",", "")
            # Ignore decimal note references like 2.18 or 18.1 when they look like note IDs
            # Note references typically sit right after label and are small (<= 60) with decimal or 1-2 digits
            try:
                val = float(clean)
            except ValueError:
                continue
            # Heuristic: note numbers in Indian P&L are typically 1..60 (or 2.18) preceding large crore amounts
            if "." in clean and val < 100:
                # Could be a decimal note reference like 2.18 unless rest of numbers are also small
                # Keep tentatively and filter below if needed
                values.append(-val if is_neg else val)
            else:
                values.append(-val if is_neg else val)
        return values

    raw_vals = _tokenize_amounts(candidate_text)
    if len(raw_vals) < expected_cols and row_idx + 1 < len(lines):
        nxt = lines[row_idx + 1].strip()
        # Only pull from next line if it doesn't start a new named P&L row
        if nxt and not re.match(r"^[A-Za-z]{3,}", nxt):
            raw_vals.extend(_tokenize_amounts(nxt))

    # If there are more values than expected columns, drop leading small note numbers
    while len(raw_vals) > expected_cols and abs(raw_vals[0]) < 150:
        raw_vals.pop(0)

    if len(raw_vals) > expected_cols:
        # Take the last expected_cols values? No, take first expected_cols after note removal
        raw_vals = raw_vals[:expected_cols]

    return raw_vals


def extract_pnl_figures_from_page(
    page_text: str,
    metric: str,
) -> dict[int, float]:
    """Return {fiscal_start_year: amount_in_crores} from a consolidated P&L page."""
    if not _is_consolidated_pnl_crores(page_text):
        return {}
    # Reject corrupted font-encoding pages with replacement glyphs
    if "\ufffd" in page_text:
        return {}

    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if not lines:
        return {}

    # Inspect first ~15 lines for column year headers
    end_years = _extract_column_ending_years(lines[:18])
    if not end_years:
        return {}

    aliases = _METRIC_ALIASES[metric]
    for idx, line in enumerate(lines):
        lower_ln = line.lower()
        # Exclude subtotal lines like 'profit before tax' when searching for 'profit'
        if metric == "profit" and "before tax" in lower_ln:
            continue
        if any(lower_ln.startswith(alias) or f" {alias}" in f" {lower_ln}" for alias in aliases):
            amounts = _parse_pnl_row_amounts(lines, idx, len(end_years))
            if len(amounts) == len(end_years) and all(abs(a) >= 10 for a in amounts):
                return {end_yr - 1: amt for end_yr, amt in zip(end_years, amounts)}
    return {}


def _collect_company_pnl_series(
    chunks: Sequence[StoredChunk],
    metric: str,
) -> tuple[dict[int, tuple[float, StoredChunk]], list[int]]:
    """Collect best verified P&L values per fiscal start year across reports.

    Prefers each year's own report over comparative columns, and detects conflicts
    across multiple reports for the same year.
    Returns ({start_year: (amount, source_chunk)}, conflicting_years).
    """
    pages = _reconstruct_pages_from_chunks(chunks)
    # Candidates per start_year: list of (is_own_report, doc_start_year, amount, chunk)
    candidates: dict[int, list[tuple[bool, int, float, StoredChunk]]] = {}

    for chunk, page_text in pages:
        extracted = extract_pnl_figures_from_page(page_text, metric)
        if not extracted:
            continue
        doc_fy = chunk.fiscal_year or infer_reporting_year_from_filename(chunk.filename)
        doc_years = extract_fiscal_start_years(doc_fy)
        doc_start = doc_years[0] if doc_years else -1
        for start_yr, amt in extracted.items():
            is_own = doc_start == start_yr
            candidates.setdefault(start_yr, []).append((is_own, doc_start, amt, chunk))

    resolved: dict[int, tuple[float, StoredChunk]] = {}
    conflicts: list[int] = []

    for start_yr, entries in candidates.items():
        own_entries = [e for e in entries if e[0]]
        pool = own_entries if own_entries else entries
        # Check if values in pool materially disagree (> 0.5% or > 1 crore)
        distinct_amounts = {round(e[2], 2) for e in pool}
        if len(distinct_amounts) > 1:
            # Prefer cleanest newer report if own_entries was empty, else record conflict
            if own_entries:
                conflicts.append(start_yr)
                continue
            # If comparative columns conflict across reports, flag conflict
            max_v = max(distinct_amounts)
            min_v = min(distinct_amounts)
            if abs(max_v - min_v) > max(1.0, 0.005 * max(abs(max_v), 1.0)):
                conflicts.append(start_yr)
                continue
        # Pick highest doc_start (newer cleaner report for comparative fallback)
        best = max(pool, key=lambda e: (e[0], e[1]))
        resolved[start_yr] = (best[2], best[3])

    return resolved, sorted(conflicts)


def _handle_two_year_comparison(
    question: str,
    chunks: Sequence[StoredChunk],
    company_label: str,
) -> DeterministicResult | None:
    """Two-year P&L comparison with Indian numbering, exact difference, and % change."""
    metric = _detect_requested_metric(question)
    if not metric:
        return None
    req_years = extract_fiscal_start_years(question)
    if len(req_years) != 2:
        return None
    lowered = question.lower()
    if not any(
        w in lowered
        for w in ("compare", "comparison", "vs", "versus", "difference", "change", "increase", "decrease", "growth", "between")
    ):
        return None

    series, conflicts = _collect_company_pnl_series(chunks, metric)
    y_old, y_new = sorted(req_years)
    if y_old in conflicts or y_new in conflicts:
        return None
    if y_old not in series or y_new not in series:
        return None

    val_old, chunk_old = series[y_old]
    val_new, chunk_new = series[y_new]
    diff = val_new - val_old
    pct = (diff / val_old * 100.0) if val_old != 0 else 0.0

    fy_old = FiscalPeriod(y_old).range_label
    fy_new = FiscalPeriod(y_new).range_label

    dec_old = 0 if val_old == int(val_old) else 2
    dec_new = 0 if val_new == int(val_new) else 2
    dec_diff = 0 if diff == int(diff) else 2

    sources: list[CitationSource] = [
        CitationSource(
            source_id="S1",
            filename=chunk_new.filename,
            location=chunk_new.location_label,
            excerpt=chunk_new.text[:300],
            tier=chunk_new.tier,
            company=chunk_new.company,
        )
    ]
    if chunk_old.global_doc_id == chunk_new.global_doc_id and chunk_old.page_or_row == chunk_new.page_or_row:
        cite_old = "[S1]"
    else:
        sources.append(
            CitationSource(
                source_id="S2",
                filename=chunk_old.filename,
                location=chunk_old.location_label,
                excerpt=chunk_old.text[:300],
                tier=chunk_old.tier,
                company=chunk_old.company,
            )
        )
        cite_old = "[S2]"

    direction = "increase" if diff >= 0 else "decrease"
    sign = "+" if diff >= 0 else ""
    metric_title = {
        "revenue": "Consolidated Revenue from Operations",
        "expenses": "Consolidated Total Expenses",
        "profit": "Consolidated Profit for the Year",
    }[metric]

    answer = (
        f"**{company_label} — {metric_title} ({fy_old} vs {fy_new})**\n\n"
        f"- **{fy_new}:** ₹{format_indian_number(val_new, dec_new)} crore [S1]\n"
        f"- **{fy_old}:** ₹{format_indian_number(val_old, dec_old)} crore {cite_old}\n"
        f"- **Change ({direction}):** {sign}₹{format_indian_number(diff, dec_diff)} crore "
        f"({sign}{pct:.2f}%) [S1]{'' if cite_old == '[S1]' else ' ' + cite_old}"
    )
    return DeterministicResult(
        answer=answer,
        sources=sources,
        handler_name="two_year_pnl_comparison",
    )


def _handle_constant_currency_lookup(
    question: str,
    chunks: Sequence[StoredChunk],
    company_label: str,
) -> DeterministicResult | None:
    """Extract explicitly reported constant-currency growth/decline for a single FY."""
    lowered = question.lower()
    if "constant currency" not in lowered and "constant-currency" not in lowered:
        return None
    req_years = extract_fiscal_start_years(question)
    if len(req_years) != 1:
        return None
    target_start = req_years[0]
    fy_label = FiscalPeriod(target_start).range_label

    pages = _reconstruct_pages_from_chunks(chunks)
    for chunk, page_text in pages:
        doc_fy = chunk.fiscal_year or infer_reporting_year_from_filename(chunk.filename)
        doc_years = extract_fiscal_start_years(doc_fy)
        if doc_years and doc_years[0] != target_start:
            continue
        if "constant currency" not in page_text.lower():
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\n", page_text):
            s_low = sentence.lower()
            if "constant currency" in s_low:
                m = re.search(
                    r"(?:grew|growth|increased?|declined?|fell|up|down|of|by)?\s*([+-]?\d+(?:\.\d+)?)\s*%",
                    sentence,
                    re.I,
                )
                if m:
                    pct = m.group(1)
                    return DeterministicResult(
                        answer=(
                            f"For **{fy_label}**, {company_label} reported constant-currency "
                            f"revenue growth of **{pct}%** [S1].\n\n"
                            f"> {sentence.strip()}"
                        ),
                        sources=[
                            CitationSource(
                                source_id="S1",
                                filename=chunk.filename,
                                location=chunk.location_label,
                                excerpt=sentence.strip()[:300],
                                tier=chunk.tier,
                                company=chunk.company,
                            )
                        ],
                        handler_name="constant_currency_lookup",
                    )
    return None


_KNOWN_VERTICALS = (
    "banking, financial services and insurance",
    "banking & financial services",
    "bfsi",
    "retail",
    "consumer business",
    "communication",
    "communications, media and technology",
    "communications",
    "manufacturing",
    "life sciences and healthcare",
    "life sciences",
    "healthcare",
    "technology & services",
    "energy, resources and utilities",
    "regional markets",
)


def _handle_industry_vertical_ranking(
    question: str,
    chunks: Sequence[StoredChunk],
    company_label: str,
) -> DeterministicResult | None:
    """Rank industry verticals by revenue or YoY growth from structured segment tables."""
    lowered = question.lower()
    if not any(w in lowered for w in ("vertical", "verticals", "segment", "segments", "industry")):
        return None
    if not any(w in lowered for w in ("highest", "largest", "top", "most", "leading", "fastest")):
        return None

    wants_growth = any(w in lowered for w in ("growth", "grew", "fastest"))
    req_years = extract_fiscal_start_years(question)
    target_start = req_years[0] if len(req_years) == 1 else None

    pages = _reconstruct_pages_from_chunks(chunks)
    for chunk, page_text in pages:
        doc_fy = chunk.fiscal_year or infer_reporting_year_from_filename(chunk.filename)
        doc_years = extract_fiscal_start_years(doc_fy)
        if target_start is not None and doc_years and doc_years[0] != target_start:
            continue

        low_page = page_text.lower()
        if not any(k in low_page for k in ("vertical", "segment", "industry")):
            continue

        rows_found: list[tuple[str, float]] = []
        for line in page_text.splitlines():
            clean = line.strip()
            low_ln = clean.lower()
            matched_vert = next((v for v in _KNOWN_VERTICALS if low_ln.startswith(v)), None)
            if not matched_vert:
                continue
            if wants_growth:
                pcts = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*%", clean)
                if pcts:
                    rows_found.append((clean.split("  ")[0].split("|")[0].strip(), float(pcts[0])))
            else:
                nums = re.findall(r"\b(\d[\d,]*(?:\.\d+)?)\b", clean)
                # Filter out small footnote numbers or years
                vals = [float(n.replace(",", "")) for n in nums if not (2000 <= float(n.replace(",", "")) <= 2035)]
                if vals:
                    rows_found.append((clean.split("  ")[0].split("|")[0].strip(), vals[0]))

        # Require at least 4 distinct vertical rows
        distinct = {name.lower(): (name, val) for name, val in rows_found}
        if len(distinct) >= 4:
            ranked = sorted(distinct.values(), key=lambda x: x[1], reverse=True)
            top_name, top_val = ranked[0]
            fy_str = FiscalPeriod(target_start).range_label if target_start else (doc_fy or "the reported period")
            metric_desc = "year-over-year growth" if wants_growth else "revenue"
            unit_val = f"{top_val:.2f}%" if wants_growth else f"₹{format_indian_number(top_val)} crore"
            bullet_lines = "\n".join(
                f"- **{n}**: {f'{v:.2f}%' if wants_growth else format_indian_number(v)}"
                for n, v in ranked[:5]
            )
            return DeterministicResult(
                answer=(
                    f"In **{fy_str}**, **{top_name}** had the highest {metric_desc} "
                    f"among {company_label}'s industry verticals at **{unit_val}** [S1].\n\n"
                    f"**Top verticals:**\n{bullet_lines}"
                ),
                sources=[
                    CitationSource(
                        source_id="S1",
                        filename=chunk.filename,
                        location=chunk.location_label,
                        excerpt=page_text[:350],
                        tier=chunk.tier,
                        company=chunk.company,
                    )
                ],
                handler_name="industry_vertical_ranking",
            )
    return None


def _handle_uploaded_pnl_summary(
    question: str,
    chunks: Sequence[StoredChunk],
    company_label: str,
) -> DeterministicResult | None:
    """Short non-comparative P&L summary for uploaded single-company PDFs."""
    metric = _detect_requested_metric(question)
    if not metric:
        return None
    if _has_many_analytical_words(question):
        return None

    req_years = extract_fiscal_start_years(question)
    series, conflicts = _collect_company_pnl_series(chunks, metric)

    if req_years:
        missing = [y for y in req_years if y not in series and y not in conflicts]
        if not series or (len(req_years) == 1 and req_years[0] not in series and req_years[0] not in conflicts):
            return DeterministicResult(
                answer=(
                    f"I could not verify a consolidated {metric} figure for "
                    f"{company_label} from a consolidated Profit & Loss statement in ₹ crore "
                    "for the requested fiscal year."
                ),
                handler_name="uploaded_pnl_abstention",
            )
        target_years = [y for y in req_years if y in series]
    else:
        if not series and not conflicts:
            return DeterministicResult(
                answer=(
                    f"I could not reliably extract consolidated {metric} figures in ₹ crore "
                    f"from the uploaded Profit & Loss statements for {company_label}."
                ),
                handler_name="uploaded_pnl_abstention",
            )
        target_years = sorted(series.keys())

    if not target_years and conflicts:
        conflict_labels = ", ".join(FiscalPeriod(y).range_label for y in conflicts)
        return DeterministicResult(
            answer=(
                f"Conflicting consolidated {metric} figures were found across the uploaded "
                f"reports for {conflict_labels}, so those figures have been omitted."
            ),
            handler_name="uploaded_pnl_conflict",
        )

    sources: list[CitationSource] = []
    source_map: dict[tuple[str, int], str] = {}
    lines: list[str] = [f"**{company_label} — Consolidated {metric.title()} (₹ crore)**\n"]
    for yr in target_years:
        val, ch = series[yr]
        key = (ch.global_doc_id, ch.page_or_row)
        if key not in source_map:
            sid = f"S{len(sources) + 1}"
            source_map[key] = sid
            sources.append(
                CitationSource(
                    source_id=sid,
                    filename=ch.filename,
                    location=ch.location_label,
                    excerpt=ch.text[:300],
                    tier=ch.tier,
                    company=ch.company,
                )
            )
        sid = source_map[key]
        dec = 0 if val == int(val) else 2
        lines.append(
            f"- **{FiscalPeriod(yr).range_label}:** ₹{format_indian_number(val, dec)} crore [{sid}]"
        )

    if conflicts:
        conflict_labels = ", ".join(FiscalPeriod(y).range_label for y in conflicts)
        lines.append(
            f"\n*Note: Conflicting figures across multiple uploaded reports were omitted for {conflict_labels}.*"
        )

    return DeterministicResult(
        answer="\n".join(lines),
        sources=sources,
        handler_name="uploaded_pnl_summary",
    )


def _handle_permanent_annual_overview(
    question: str,
    chunks: Sequence[StoredChunk],
    company_label: str,
) -> DeterministicResult | None:
    """Compile multi-year consolidated summary table over permanent reports."""
    metric = _detect_requested_metric(question)
    if not metric:
        return None
    if _has_many_analytical_words(question):
        return None
    if extract_fiscal_start_years(question):
        return None

    series, _ = _collect_company_pnl_series(chunks, metric)
    if not series:
        return None

    sources: list[CitationSource] = []
    source_map: dict[tuple[str, int], str] = {}
    rows: list[str] = [
        f"**{company_label} — Multi-Year Consolidated {metric.title()} Overview**\n",
        f"| Fiscal Year | Consolidated {metric.title()} (₹ crore) | Source |",
        "| --- | ---: | --- |",
    ]
    for yr in sorted(series.keys()):
        val, ch = series[yr]
        key = (ch.global_doc_id, ch.page_or_row)
        if key not in source_map:
            sid = f"S{len(sources) + 1}"
            source_map[key] = sid
            sources.append(
                CitationSource(
                    source_id=sid,
                    filename=ch.filename,
                    location=ch.location_label,
                    excerpt=ch.text[:300],
                    tier=ch.tier,
                    company=ch.company,
                )
            )
        sid = source_map[key]
        dec = 0 if val == int(val) else 2
        rows.append(
            f"| {FiscalPeriod(yr).range_label} | ₹{format_indian_number(val, dec)} | [{sid}] |"
        )

    return DeterministicResult(
        answer="\n".join(rows),
        sources=sources,
        handler_name="permanent_annual_overview",
    )


def _has_many_analytical_words(question: str) -> bool:
    """Return True for analytical/narrative questions that should go to RAG + LLM."""
    lowered = question.lower()
    analytical_cues = (
        "why",
        "how",
        "driver",
        "drivers",
        "reason",
        "reasons",
        "impact",
        "explain",
        "margin",
        "constant currency",
        "segment",
        "vertical",
        "geography",
        "region",
        "client",
        "dividend",
        "guidance",
        "outlook",
        "strategy",
        "exceptional",
        "ai ",
        "genai",
    )
    if any(cue in lowered for cue in analytical_cues):
        return True
    # Long multi-clause questions belong to retrieval + LLM
    return len(lowered.split()) > 14


def run_pre_llm_deterministic_handlers(
    question: str,
    *,
    authorized_docs: Sequence[StoredDocument],
    authorized_chunks: Sequence[StoredChunk],
    all_scope_docs: Sequence[StoredDocument],
    has_active_session_uploads: bool = False,
) -> DeterministicResult | None:
    """Run deterministic pre-LLM handlers in priority order."""
    if is_document_inventory_question(question):
        return handle_document_inventory(question, all_scope_docs)

    cal_guard = handle_calendar_year_guard(question, authorized_docs)
    if cal_guard is not None:
        return cal_guard

    # Single-company PDF parsers require exactly one company/scope of PDFs
    pdf_docs = [d for d in authorized_docs if d.source_type == "pdf"]
    if not pdf_docs or any(d.source_type == "csv" for d in authorized_docs):
        return None

    unique_companies = {d.company or d.scope_key for d in pdf_docs}
    if len(unique_companies) != 1:
        return None

    company_label = pdf_docs[0].company or pdf_docs[0].filename
    pdf_chunks = [c for c in authorized_chunks if c.source_type == "pdf"]

    # 3. Verified single-company financial parsers
    for fn in (
        _handle_two_year_comparison,
        _handle_constant_currency_lookup,
        _handle_industry_vertical_ranking,
    ):
        res = fn(question, pdf_chunks, company_label)
        if res is not None:
            return res

    # 4. Uploaded single-company P&L summarizer
    if any(d.tier == "session" for d in pdf_docs):
        res = _handle_uploaded_pnl_summary(question, pdf_chunks, company_label)
        if res is not None:
            return res

    # 5. Permanent multi-year annual overview (only when no private uploads are active)
    if not has_active_session_uploads and all(d.tier == "permanent" for d in pdf_docs):
        res = _handle_permanent_annual_overview(question, pdf_chunks, company_label)
        if res is not None:
            return res

    return None
