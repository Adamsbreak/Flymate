from __future__ import annotations

import threading
from typing import Any

import httpx

from config.settings import settings


# --------------- Multi-agent token tracker ---------------

class _MultiAgentTokenTracker:
    """Thread-safe accumulator for multi-agent LLM token usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_call_count = 0

    def record(self, usage: dict[str, Any]) -> None:
        with self._lock:
            self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            self.total_tokens += int(usage.get("total_tokens", 0) or 0)
            self.llm_call_count += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "llm_call_count": self.llm_call_count,
            }

    def reset(self) -> None:
        with self._lock:
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.total_tokens = 0
            self.llm_call_count = 0


multi_agent_token_tracker = _MultiAgentTokenTracker()


# --------------- LLM functions ---------------


def llm_ready() -> bool:
    return bool(settings.LLM_API_KEY and settings.LLM_BASE_URL and settings.LLM_MODEL)


def chat_completion(
    prompt: str,
    system_prompt: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    if settings.LLM_PROVIDER == "mock" or not llm_ready():
        raise RuntimeError("LLM provider is not configured")

    payload = {
        "model": settings.LLM_MODEL,
        "messages": [],
        "temperature": settings.LLM_TEMPERATURE if temperature is None else float(temperature),
        "max_tokens": settings.LLM_MAX_TOKENS if max_tokens is None else int(max_tokens),
    }
    extra_body = getattr(settings, "LLM_EXTRA_BODY", None)
    if isinstance(extra_body, dict):
        payload.update(extra_body)
    if system_prompt:
        payload["messages"].append({"role": "system", "content": system_prompt})
    payload["messages"].append({"role": "user", "content": prompt})

    headers = {
        "Authorization": f"Bearer {settings.LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{settings.LLM_BASE_URL.rstrip('/')}/chat/completions",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()

    # Track token usage for multi-agent architecture
    usage = data.get("usage") or {}
    if usage:
        multi_agent_token_tracker.record(usage)

    return str(data["choices"][0]["message"]["content"])


def chat_completion_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str = "auto",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Call the LLM with function-calling tools and return the full API response dict.

    The response contains ``choices`` (with possible ``tool_calls``) and ``usage``
    (with ``prompt_tokens``, ``completion_tokens``, ``total_tokens``).
    """
    if settings.LLM_PROVIDER == "mock" or not llm_ready():
        raise RuntimeError("LLM provider is not configured")

    payload: dict[str, Any] = {
        "model": settings.LLM_MODEL,
        "messages": messages,
        "temperature": settings.LLM_TEMPERATURE if temperature is None else float(temperature),
        "max_tokens": settings.LLM_MAX_TOKENS if max_tokens is None else int(max_tokens),
    }
    extra_body = getattr(settings, "LLM_EXTRA_BODY", None)
    if isinstance(extra_body, dict):
        payload.update(extra_body)
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice

    headers = {
        "Authorization": f"Bearer {settings.LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=120) as client:
        response = client.post(
            f"{settings.LLM_BASE_URL.rstrip('/')}/chat/completions",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()

    return data
