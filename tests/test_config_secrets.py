"""Tests for centralized configuration limits and secret resolution."""

from __future__ import annotations

import sys
import types

from src import config


def test_config_limits_match_spec() -> None:
    assert config.MAX_PDF_MB == 20
    assert config.MAX_CSV_MB == 10
    assert config.MAX_UPLOAD_FILES == 5
    assert config.MAX_TOTAL_UPLOAD_MB == 50
    assert config.MAX_PDF_PAGES == 500
    assert config.MAX_CSV_ROWS == 30_000
    assert config.TOP_K_RETRIEVAL == 9
    assert config.MODULAR_TOP_K_RETRIEVAL == 8
    assert config.GROQ_TEMPERATURE == 0.0
    assert config.GROQ_REASONING_EFFORT == "low"


def test_secret_resolution_prefers_streamlit_secrets_over_env(monkeypatch) -> None:
    fake_st = types.SimpleNamespace(
        secrets={"GROQ_API_KEY": "gsk_from_cloud_secrets", "GROQ_MODEL": "cloud-model"}
    )
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env")

    assert config.get_groq_api_key() == "gsk_from_cloud_secrets"
    assert config.get_groq_model() == "cloud-model"


def test_placeholder_api_key_treated_as_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "streamlit", types.SimpleNamespace(secrets={}))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_your_groq_api_key_here")
    assert config.get_groq_api_key() is None
