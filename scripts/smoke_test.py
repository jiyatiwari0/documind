"""Minimal offline smoke test opening permanent DB read-only and verifying summary & retrieval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import PERMANENT_DB_PATH
from src.pipeline import answer_question
from src.retrieval import retrieve_relevant_chunks
from src.storage import SessionStore, open_permanent_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal offline smoke test.")
    parser.add_argument(
        "--allow-missing-db",
        action="store_true",
        help="Exit cleanly with synthetic check if permanent DB has not been built yet.",
    )
    args = parser.parse_args()

    perm_store = open_permanent_db(PERMANENT_DB_PATH)
    if perm_store is None:
        msg = f"Permanent database not found at {PERMANENT_DB_PATH}."
        if args.allow_missing_db:
            print(f"[SKIP] {msg}")
            return 0
        print(f"[FAIL] {msg}")
        return 1

    try:
        docs = perm_store.list_documents()
        print(f"Loaded {len(docs)} permanent report(s).")
        session = SessionStore()
        res = answer_question(
            "What is the annual revenue?",
            permanent_store=perm_store,
            session_store=session,
        )
        print(f"Summary handler: {res.handler}\n{res.answer[:300]}")
        hits = retrieve_relevant_chunks(
            "total expenses 2024-25",
            authorized_docs=docs,
            permanent_store=perm_store,
        )
        print(f"Expense query hits: {len(hits)}")
        return 0 if hits else 1
    finally:
        perm_store.close()


if __name__ == "__main__":
    raise SystemExit(main())
