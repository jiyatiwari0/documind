"""Offline deployment preflight checker for ReportLens AI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import PERMANENT_DB_PATH, get_groq_api_key
from src.storage import open_permanent_db

REQUIRED_FILES = (
    "app.py",
    "requirements.txt",
    ".gitignore",
    ".streamlit/config.toml",
    "src/config.py",
    "src/storage.py",
    "src/pipeline.py",
)

REQUIRED_GITIGNORE_TOKENS = (
    ".env",
    ".streamlit/secrets.toml",
    "REPORTLENS_DETAILED_GUIDE.md",
    "data/pdfs/",
    "eval/outputs/",
)

FORBIDDEN_TRACKED_PATTERNS = (
    ".env",
    ".streamlit/secrets.toml",
    "REPORTLENS_DETAILED_GUIDE.md",
)


def run_preflight(
    root: Path = BASE_DIR,
    *,
    require_permanent_db: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Run offline release-readiness checks without exposing secrets.

    Returns (passed, messages, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    # 1. Required deployment files
    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            errors.append(f"Missing required deployment file: {rel}")
    info.append(f"Checked {len(REQUIRED_FILES)} required deployment files.")

    # 2. .gitignore exclusions
    gitignore_path = root / ".gitignore"
    if gitignore_path.is_file():
        gi_text = gitignore_path.read_text(encoding="utf-8")
        for token in REQUIRED_GITIGNORE_TOKENS:
            if token not in gi_text:
                errors.append(f".gitignore is missing required exclusion: {token}")
    else:
        errors.append("Missing .gitignore file.")

    # 3. Read-only SQLite FTS5 permanent database check
    db_path = root / "data" / "permanent_index.db" if root != BASE_DIR else PERMANENT_DB_PATH
    if db_path.exists():
        store = open_permanent_db(db_path)
        if store is None:
            errors.append(f"Permanent SQLite DB exists at {db_path} but failed read-only FTS5 check.")
        else:
            docs = store.list_documents()
            hits = store.search_fts('"revenue"', limit=3)
            info.append(
                f"Permanent DB OK (read-only): {len(docs)} docs, {store.count_chunks()} chunks, "
                f"sample search hits={len(hits)}."
            )
            store.close()
    else:
        msg = f"Permanent DB not present at {db_path} (expected if source PDFs are not bundled yet)."
        if require_permanent_db:
            errors.append(msg)
        else:
            warnings.append(msg)

    # 4. Optional environment key presence (never print key value!)
    if get_groq_api_key():
        info.append("GROQ_API_KEY is configured (value redacted).")
    else:
        warnings.append("GROQ_API_KEY is not set in local environment/.streamlit/secrets.toml.")

    # 5. Optional Git tracking safety check
    if (root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "ls-files"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
                for path_str in tracked:
                    if path_str in FORBIDDEN_TRACKED_PATTERNS:
                        errors.append(f"Forbidden sensitive/excluded file is tracked by git: {path_str}")
                    if path_str.endswith(".pdf") and not path_str.startswith("tests/fixtures/"):
                        errors.append(f"Original PDF should not be tracked in git: {path_str}")
                    if path_str.startswith("eval/outputs/") or path_str.startswith("eval/results/"):
                        errors.append(f"Private evaluation output should not be tracked in git: {path_str}")
                info.append(f"Git tracking check inspected {len(tracked)} tracked file(s).")
        except OSError:
            warnings.append("git binary unavailable; skipped git tracking check.")

    passed = len(errors) == 0
    return passed, info + errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Deployment preflight readiness check.")
    parser.add_argument(
        "--require-permanent-db",
        action="store_true",
        help="Fail if data/permanent_index.db is missing.",
    )
    args = parser.parse_args()

    passed, messages, warnings = run_preflight(
        require_permanent_db=args.require_permanent_db
    )
    for m in messages:
        print(f"[INFO/ERR] {m}")
    for w in warnings:
        print(f"[WARN] {w}")
    print("PREFLIGHT PASSED" if passed else "PREFLIGHT FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
