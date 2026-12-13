"""Shared company identity, scope key, and fiscal-year parsing helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

KNOWN_COMPANY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("TCS", ("tata consultancy services", "tcs")),
    ("Infosys", ("infosys", "infy")),
    ("Wipro", ("wipro",)),
    ("HCLTech", ("hcltech", "hcl tech", "hcl technologies", "hcl")),
    ("Reliance", ("reliance industries", "reliance", "ril")),
)

KNOWN_COMPANIES: tuple[str, ...] = tuple(name for name, _ in KNOWN_COMPANY_PATTERNS)


@dataclass(frozen=True)
class FiscalPeriod:
    """Normalized Indian corporate fiscal year (April 1 to March 31)."""

    start_year: int

    @property
    def end_year(self) -> int:
        return self.start_year + 1

    @property
    def range_label(self) -> str:
        return f"{self.start_year}-{str(self.end_year)[-2:]}"

    @property
    def fy_label(self) -> str:
        return f"FY{self.end_year}"


def normalize_company_name(raw_name: str) -> str:
    """Canonicalize a known company alias, returning '' if unrecognized."""
    lowered = re.sub(r"[^a-z0-9]+", " ", (raw_name or "").lower()).strip()
    if not lowered:
        return ""
    for canonical, aliases in KNOWN_COMPANY_PATTERNS:
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                return canonical
    return ""


def detect_companies_in_text(text: str) -> list[str]:
    """Return ordered unique canonical company names mentioned in text."""
    lowered = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
    if not lowered:
        return []
    found: list[str] = []
    for canonical, aliases in KNOWN_COMPANY_PATTERNS:
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                if canonical not in found:
                    found.append(canonical)
                break
    return found


def infer_company_and_scope(filename: str, *, tier: str, doc_uid_hint: str = "") -> tuple[str, str]:
    """Infer canonical company name and isolation scope_key from filename/tier.

    Permanent reports and uploads matching known company naming patterns are
    grouped under their canonical company scope. Unrecognized uploads receive an
    isolated per-file scope rather than guessing a company.
    """
    company = normalize_company_name(filename)
    if company:
        return company, f"company:{company}"
    if tier == "permanent":
        # Permanent corpus defaults to TCS when filename is unlabelled, though
        # actual TCS reports match 'tcs'.
        return "TCS", "company:TCS"
    suffix = doc_uid_hint or filename
    return "", f"file:{suffix}"


def _two_digit_to_full_year(two_digits: int) -> int:
    return 2000 + two_digits if two_digits < 80 else 1900 + two_digits


def extract_fiscal_start_years(text: str) -> list[int]:
    """Extract ordered unique fiscal start years from range and FY/AR notations.

    Examples:
    - '2024-25' or '2024-2025' -> 2024
    - 'FY 2025' / 'FY25' / 'FY2025' -> 2024 (year ending March 31, 2025)
    - 'year ended March 31, 2025' -> 2024
    """
    if not text:
        return []
    years: list[int] = []

    def _add(start_yr: int) -> None:
        if 1990 <= start_yr <= 2100 and start_yr not in years:
            years.append(start_yr)

    # 1. Explicit range formats: 2024-25, 2024–2025, FY 2024-25, 2024_25
    for match in re.finditer(
        r"(?<!\d)(20\d{2}|19\d{2})\s*[-–_/]\s*(\d{2,4})(?!\d)", text
    ):
        start_yr = int(match.group(1))
        end_raw = match.group(2)
        end_yr = int(end_raw) if len(end_raw) == 4 else _two_digit_to_full_year(int(end_raw))
        if end_yr == start_yr + 1:
            _add(start_yr)

    # 2. FY / AR / Year ended March 31 notations (ending-year convention)
    # Remove already-matched range strings so 'FY 2024-25' isn't also parsed as FY2024
    cleaned = re.sub(r"(?<!\d)(?:20\d{2}|19\d{2})\s*[-–_/]\s*\d{2,4}(?!\d)", " ", text)

    for match in re.finditer(
        r"(?:fy|f\.y\.|ar|annual[-_\s]*report)\s*[-_:\s]*(\d{2,4})\b",
        cleaned,
        flags=re.IGNORECASE,
    ):
        raw = match.group(1)
        end_yr = int(raw) if len(raw) == 4 else _two_digit_to_full_year(int(raw))
        _add(end_yr - 1)

    for match in re.finditer(
        r"(?:year\s+ended|ended\s+on|march\s+31[,\s]+|31\s+march[,\s]+)(20\d{2}|19\d{2})\b",
        cleaned,
        flags=re.IGNORECASE,
    ):
        end_yr = int(match.group(1))
        _add(end_yr - 1)

    return years


def infer_reporting_year_from_filename(filename: str) -> str:
    """Infer canonical fiscal range (e.g. '2024-25') from a PDF filename."""
    if not filename:
        return ""
    # Normalize separators so tags like 'tcs-ar-26.pdf' or 'infy_fy25.pdf' match
    years = extract_fiscal_start_years(filename)
    if years:
        return FiscalPeriod(years[0]).range_label

    # Handle bare trailing 2-digit report tags like 'ar26' or '-25.'
    match = re.search(r"(?:ar|fy)[-_]?(\d{2})(?:\D|$)", filename, flags=re.IGNORECASE)
    if match:
        end_yr = _two_digit_to_full_year(int(match.group(1)))
        return FiscalPeriod(end_yr - 1).range_label

    # Standalone 4-digit year in filename (e.g. 'Annual_Report_2025.pdf')
    match4 = re.search(r"(?<!\d)(20\d{2})(?!\d)", filename)
    if match4:
        end_yr = int(match4.group(1))
        return FiscalPeriod(end_yr - 1).range_label

    return ""


def format_indian_number(value: float | int, decimals: int = 0) -> str:
    """Format a number using the Indian numbering system (1,23,456)."""
    negative = value < 0
    abs_val = abs(value)
    if decimals > 0:
        formatted = f"{abs_val:.{decimals}f}"
        int_part, frac_part = formatted.split(".")
    else:
        int_part = str(int(round(abs_val)))
        frac_part = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        pairs: list[str] = []
        while len(rest) > 2:
            pairs.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            pairs.append(rest)
        grouped = ",".join(reversed(pairs)) + "," + last_three

    prefix = "-" if negative else ""
    return f"{prefix}{grouped}.{frac_part}" if frac_part else f"{prefix}{grouped}"
