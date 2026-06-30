from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def disable_external_llm_in_unit_tests(monkeypatch):
    def disabled_completion(*args, **kwargs):
        raise RuntimeError("LLM disabled in unit tests")

    monkeypatch.setattr("tools.llm_api.chat_completion", disabled_completion)
