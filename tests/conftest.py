"""Shared synthetic PDF/CSV fixtures and mock LLM helpers for offline pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import pymupdf as fitz
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def build_synthetic_pdf(
    pages_lines: Sequence[Sequence[str]],
    *,
    metadata: dict[str, str] | None = None,
) -> bytes:
    """Create a synthetic text-based PDF in memory using PyMuPDF."""
    doc = fitz.open()
    if metadata:
        doc.set_metadata(metadata)
    for lines in pages_lines:
        page = doc.new_page()
        y = 50
        for line in lines:
            page.insert_text((45, y), line, fontsize=10.5)
            y += 16
    raw = doc.tobytes()
    doc.close()
    return raw


class MockLLMClient:
    """Deterministic mock LLM client for offline pipeline tests."""

    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls: list[dict] = []

    def generate_answer(
        self,
        question: str,
        evidence_blocks: list[tuple[str, str]],
        chat_history: Sequence[dict[str, str]] = (),
    ) -> str:
        self.calls.append(
            {
                "question": question,
                "evidence_blocks": evidence_blocks,
                "chat_history": list(chat_history),
            }
        )
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.fixture
def make_pdf():
    return build_synthetic_pdf
