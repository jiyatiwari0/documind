"""Convenience CLI entry point for deterministic rescoring into a fresh output directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from eval.audit_results import rescore_saved_results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically rescore saved evaluation outputs into a fresh directory."
    )
    parser.add_argument("input_json", type=Path)
    parser.add_argument("dest_dir", type=Path)
    args = parser.parse_args()

    out = rescore_saved_results(args.input_json, args.dest_dir)
    print(json.dumps(out["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
