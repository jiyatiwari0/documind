"""Offline CLI builder for the bundled read-only permanent SQLite FTS5 index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import DATA_DIR, PERMANENT_DB_PATH
from src.metadata import infer_company_and_scope, infer_reporting_year_from_filename
from src.pdf_ingest import extract_runtime_pdf
from src.storage import PermanentIndexWriter
from src.upload_policy import compute_sha256


def build_permanent_index(
    pdf_dir: Path,
    db_path: Path,
    *,
    rebuild: bool = False,
) -> dict[str, int]:
    """Index local PDFs into the permanent SQLite FTS5 database, skipping existing SHA-256 hashes."""
    if rebuild and db_path.exists():
        db_path.unlink()

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    writer = PermanentIndexWriter(db_path)
    existing_hashes = writer.get_existing_hashes()

    indexed = 0
    skipped = 0
    try:
        for pdf_path in pdf_files:
            data = pdf_path.read_bytes()
            digest = compute_sha256(data)
            if digest in existing_hashes:
                print(f"[SKIP] {pdf_path.name} (already indexed)")
                skipped += 1
                continue

            print(f"[INDEX] {pdf_path.name}...")
            extracted = extract_runtime_pdf(
                data,
                filename=pdf_path.name,
                max_bytes=None,
                max_pages=None,
            )
            company, scope_key = infer_company_and_scope(
                pdf_path.name, tier="permanent"
            )
            fiscal_year = infer_reporting_year_from_filename(pdf_path.name)
            writer.add_document(
                filename=pdf_path.name,
                source_type="pdf",
                company=company,
                scope_key=scope_key,
                fiscal_year=fiscal_year,
                page_count=extracted.page_count,
                row_count=0,
                byte_size=len(data),
                sha256=digest,
                chunks=extracted.chunks,
            )
            existing_hashes.add(digest)
            indexed += 1
            print(
                f"        -> {extracted.page_count} pages, {len(extracted.chunks)} chunks"
            )
    finally:
        writer.optimize_and_close()

    return {"indexed": indexed, "skipped": skipped, "total_pdfs": len(pdf_files)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build permanent TCS SQLite FTS5 index.")
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=DATA_DIR / "pdfs",
        help="Directory containing source annual report PDFs.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=PERMANENT_DB_PATH,
        help="Output SQLite FTS5 database path.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete existing database and rebuild from scratch.",
    )
    args = parser.parse_args()

    if not args.pdf_dir.exists():
        print(f"PDF directory not found: {args.pdf_dir}")
        return 1

    stats = build_permanent_index(args.pdf_dir, args.db_path, rebuild=args.rebuild)
    print(
        f"Done. Indexed={stats['indexed']}, Skipped={stats['skipped']}, "
        f"Total PDFs={stats['total_pdfs']} -> {args.db_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
