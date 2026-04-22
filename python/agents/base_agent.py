from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Any

from loguru import logger

from config.settings import settings
from mcp_client import chat_completion as mcp_chat_completion
from models.schemas import TravelPlanState


class BaseAgent(ABC):
    name: str = "BaseAgent"

    def __init__(self) -> None:
        self._llm_provider = settings.LLM_PROVIDER.strip().lower()

    @property
    def llm_enabled(self) -> bool:
        return self._llm_provider != "mock" and bool(settings.LLM_API_KEY and settings.LLM_BASE_URL and settings.LLM_MODEL)

    async def run(self, state: TravelPlanState) -> TravelPlanState:
        logger.info(f"[{self.name}] starting")
        try:
            state = await self.execute(state)
            logger.info(f"[{self.name}] completed")
        except Exception as exc:
            logger.exception(f"[{self.name}] failed: {exc}")
            state.error_messages.append(f"{self.name}: {exc}")
        return state

    @abstractmethod
    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        ...

    async def call_llm(self, prompt: str, system_prompt: str = "") -> str:
        if not self.llm_enabled:
            return self._mock_llm(prompt)
        return await self._real_llm(prompt, system_prompt)

    async def call_llm_json(self, prompt: str, system_prompt: str = "") -> dict[str, Any]:
        content = await self.call_llm(prompt, system_prompt)
        return self._extract_json_object(content)

    def _mock_llm(self, prompt: str) -> str:
        return json.dumps({"response": f"[MOCK] {self.name} handled request", "prompt_preview": prompt[:80]})

    async def _real_llm(self, prompt: str, system_prompt: str = "") -> str:
        return await asyncio.to_thread(
            mcp_chat_completion,
            prompt,
            system_prompt,
            settings.LLM_TEMPERATURE,
            settings.LLM_MAX_TOKENS,
        )

    @staticmethod
    def _extract_json_object(text: str) -> dict[str, Any]:
        text = text.strip()
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = text[start:end + 1]
            value = json.loads(snippet)
            if isinstance(value, dict):
                return value
        raise ValueError(f"LLM did not return valid JSON: {text[:200]}")
