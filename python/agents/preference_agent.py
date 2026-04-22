from __future__ import annotations

from loguru import logger

from models.schemas import PlanningState, TravelPlanState

from .base_agent import BaseAgent


ALLOWED_INTERESTS = [
    "美食",
    "历史人文",
    "艺术展览",
    "自然风光",
    "购物",
    "拍照出片",
    "亲子休闲",
    "轻运动",
]


class PreferenceAgent(BaseAgent):
    name = "PreferenceAgent"

    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        if state.preferences is None:
            raise ValueError("Missing user preferences")

        pref = state.preferences
        if not pref.interests:
            pref.interests = self._default_interests(pref.travel_style.value)

        if self.llm_enabled:
            try:
                result = await self.call_llm_json(
                    prompt=(
                        "请根据这位国内旅行用户的信息，补齐最多 5 个最相关的兴趣标签，"
                        f"只能从以下标签中选择：{ALLOWED_INTERESTS}。\n"
                        f"旅行风格：{pref.travel_style.value}\n"
                        f"出发地：{pref.departure_city}\n"
                        f"用户备注：{pref.notes or '无'}\n"
                        f"已有兴趣：{pref.interests}\n"
                        '输出 JSON，例如 {"interests":["美食","历史人文"],"notes_summary":"..."}'
                    ),
                    system_prompt="你是旅行偏好整理助手，只输出有效 JSON。",
                )
                interests = [item for item in result.get("interests", []) if item in ALLOWED_INTERESTS]
                if interests:
                    pref.interests = interests[:5]
            except Exception as exc:
                logger.warning(f"[{self.name}] LLM refinement skipped: {exc}")

        state.preferences = pref
        state.state = PlanningState.RECOMMENDING_DESTINATIONS
        return state

    @staticmethod
    def _default_interests(style: str) -> list[str]:
        mapping = {
            "budget": ["美食", "自然风光", "拍照出片"],
            "comfort": ["美食", "历史人文", "购物"],
            "luxury": ["购物", "艺术展览", "美食"],
            "adventure": ["自然风光", "轻运动", "拍照出片"],
            "cultural": ["历史人文", "艺术展览", "美食"],
            "relaxation": ["亲子休闲", "自然风光", "美食"],
        }
        return mapping.get(style, ["美食", "自然风光"])
