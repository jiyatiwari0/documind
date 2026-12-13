"""Centralized configuration, limits, and secret resolution for ReportLens AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PERMANENT_DB_PATH = DATA_DIR / "permanent_index.db"

# Load local .env without overriding already-set process environment variables.
load_dotenv(BASE_DIR / ".env", override=False)

# Upload & document policy limits
MAX_PDF_MB = 20
MAX_CSV_MB = 10
MAX_PDF_BYTES = MAX_PDF_MB * 1024 * 1024
MAX_CSV_BYTES = MAX_CSV_MB * 1024 * 1024
MAX_UPLOAD_FILES = 5
MAX_TOTAL_UPLOAD_MB = 50
MAX_TOTAL_UPLOAD_BYTES = MAX_TOTAL_UPLOAD_MB * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_CSV_ROWS = 30_000
MAX_FILENAME_LENGTH = 120

# CSV profiling limits
MAX_CSV_PROFILE_COLS = 70
MAX_CSV_SAMPLE_VALUES = 8
CSV_NUMERIC_THRESHOLD = 0.75
MAX_CSV_CELL_CHARS = 500

# Chunking & retrieval parameters
RUNTIME_CHUNK_CHARS = 1900
RUNTIME_CHUNK_OVERLAP_CHARS = 240
MODULAR_CHUNK_TOKENS = 600
MODULAR_CHUNK_OVERLAP_TOKENS = 100
TOP_K_RETRIEVAL = 9
MODULAR_TOP_K_RETRIEVAL = 8
MAX_EVIDENCE_CHARS = 1650
SPARSE_PAGE_CHAR_THRESHOLD = 80
MAX_CHUNKS_PER_LOCATION = 2

# LLM configuration
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_TEMPERATURE = 0.0
GROQ_REASONING_EFFORT = "low"
GROQ_MAX_COMPLETION_TOKENS = 1200


@dataclass(frozen=True)
class IngestionSettings:
    """Configuration for the modular table-aware PDF ingestion pipeline."""

    chunk_tokens: int = MODULAR_CHUNK_TOKENS
    chunk_overlap_tokens: int = MODULAR_CHUNK_OVERLAP_TOKENS
    top_k: int = MODULAR_TOP_K_RETRIEVAL
    sparse_page_chars: int = SPARSE_PAGE_CHAR_THRESHOLD


def _read_streamlit_secret(key: str) -> str | None:
    """Safely attempt to read a secret from Streamlit without failing outside UI."""
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return None
        if key in secrets:
            value: Any = secrets[key]
            if value is not None:
                text = str(value).strip()
                return text or None
    except Exception:
        return None
    return None


def get_secret(key: str, default: str | None = None) -> str | None:
    """Resolve a configuration value from Streamlit secrets first, then env/.env."""
    st_val = _read_streamlit_secret(key)
    if st_val is not None:
        return st_val
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def get_groq_api_key() -> str | None:
    """Return configured Groq API key or None if missing/placeholder."""
    key = get_secret("GROQ_API_KEY")
    if not key or key.startswith("gsk_your_"):
        return None
    return key


def get_groq_model() -> str:
    """Return configured Groq model identifier."""
    return get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL
