from __future__ import annotations

import httpx

from config.settings import settings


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

    return str(data["choices"][0]["message"]["content"])
