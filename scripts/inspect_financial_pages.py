"""Offline financial page inspector for debugging consolidated P&L extractors on local PDFs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.deterministic import (
    _extract_column_ending_years,
    _is_consolidated_pnl_crores,
    extract_pnl_figures_from_page,
)
from src.metadata import FiscalPeriod, format_indian_number
from src.pdf_ingest import normalize_page_text

import pymupdf as fitz


def inspect_pdf_financial_pages(pdf_path: Path) -> list[dict]:
    """Scan all pages of a PDF and return candidate consolidated P&L extractions."""
    results: list[dict] = []
    doc = fitz.open(str(pdf_path))
    try:
        for idx in range(doc.page_count):
            page_num = idx + 1
            text = normalize_page_text(doc.load_page(idx).get_text("text", sort=True))
            if not _is_consolidated_pnl_crores(text):
                continue
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            headers = _extract_column_ending_years(lines[:18])
            metrics: dict[str, dict[str, float]] = {}
            for metric in ("revenue", "expenses", "profit"):
                parsed = extract_pnl_figures_from_page(text, metric)
                if parsed:
                    metrics[metric] = {
                        FiscalPeriod(y).range_label: val for y, val in sorted(parsed.items())
                    }
            results.append(
                {
                    "page": page_num,
                    "column_ending_years": headers,
                    "metrics": metrics,
                }
            )
    finally:
        doc.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect consolidated P&L candidate pages in local PDF files."
    )
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF file paths to inspect.")
    args = parser.parse_args()

    for path in args.pdfs:
        if not path.exists():
            print(f"[MISSING] {path}")
            continue
        print(f"\n=== {path.name} ===")
        pages = inspect_pdf_financial_pages(path)
        if not pages:
            print("  No consolidated P&L pages in crores detected.")
            continue
        for entry in pages:
            print(
                f"  Page {entry['page']} | Column ending years: {entry['column_ending_years']}"
            )
            for metric, mapping in entry["metrics"].items():
                formatted = ", ".join(
                    f"{fy}: ₹{format_indian_number(val)}" for fy, val in mapping.items()
                )
                print(f"    {metric}: {formatted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
