"""Shared test setup: tests never call the real LLM (protects the LLMDuckt quota)."""

import pytest

from src.utils import config


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "llmduckt")
    monkeypatch.setattr(config, "LLMDUCKT_API_KEY", "")
