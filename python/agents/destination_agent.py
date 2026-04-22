from __future__ import annotations

from datetime import datetime

from loguru import logger

from models.schemas import Destination, DestinationRecommendation, PlanningState, TravelPlanState

from .base_agent import BaseAgent


DOMESTIC_DESTINATIONS: list[dict] = [
    {
        "city": "北京",
        "country": "中国",
        "description": "适合历史人文、博物馆、美食和城市经典景点的综合型旅行。",
        "best_season": "spring,autumn",
        "visa_required": False,
        "safety_score": 9.3,
        "cost_level": "medium",
        "highlights": ["故宫", "长城", "胡同", "北京美食"],
    },
    {
        "city": "上海",
        "country": "中国",
        "description": "适合城市漫游、购物、美食、艺术展览和近代建筑体验。",
        "best_season": "spring,autumn",
        "visa_required": False,
        "safety_score": 9.2,
        "cost_level": "high",
        "highlights": ["外滩", "武康路", "陆家嘴", "本帮菜"],
    },
    {
        "city": "杭州",
        "country": "中国",
        "description": "适合轻松度假、西湖漫步、茶文化体验和江南景观。",
        "best_season": "spring,autumn",
        "visa_required": False,
        "safety_score": 9.4,
        "cost_level": "medium",
        "highlights": ["西湖", "灵隐寺", "龙井村", "河坊街"],
    },
    {
        "city": "成都",
        "country": "中国",
        "description": "适合慢节奏旅行、川味美食、熊猫和休闲放松。",
        "best_season": "spring,autumn",
        "visa_required": False,
        "safety_score": 9.0,
        "cost_level": "medium",
        "highlights": ["宽窄巷子", "熊猫基地", "火锅", "川剧"],
    },
    {
        "city": "西安",
        "country": "中国",
        "description": "适合历史古迹、博物馆和经典文化路线。",
        "best_season": "spring,autumn",
        "visa_required": False,
        "safety_score": 8.9,
        "cost_level": "medium",
        "highlights": ["兵马俑", "城墙", "钟鼓楼", "回民街"],
    },
    {
        "city": "重庆",
        "country": "中国",
        "description": "适合城市夜景、火锅、美食和山城景观。",
        "best_season": "spring,autumn,winter",
        "visa_required": False,
        "safety_score": 8.9,
        "cost_level": "medium",
        "highlights": ["洪崖洞", "解放碑", "长江索道", "火锅"],
    },
    {
        "city": "厦门",
        "country": "中国",
        "description": "适合海边休闲、轻度步行、文艺街区和周末短途。",
        "best_season": "spring,autumn,winter",
        "visa_required": False,
        "safety_score": 9.1,
        "cost_level": "medium",
        "highlights": ["鼓浪屿", "环岛路", "沙坡尾", "海鲜"],
    },
    {
        "city": "三亚",
        "country": "中国",
        "description": "适合海滨度假、放松休闲和高端酒店体验。",
        "best_season": "winter,spring",
        "visa_required": False,
        "safety_score": 8.8,
        "cost_level": "high",
        "highlights": ["海棠湾", "亚龙湾", "椰梦长廊", "海景酒店"],
    },
]


class DestinationAgent(BaseAgent):
    name = "DestinationAgent"

    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        pref = state.preferences
        if pref is None:
            raise ValueError("Missing user preferences")

        preferred_destination = (pref.preferred_destination or "").strip()
        if preferred_destination:
            selected = self._resolve_preferred_destination(preferred_destination)
            state.destination_rec = DestinationRecommendation(
                destinations=[selected],
                selected=selected,
                reasoning=f"已优先采用你指定的目的地：{selected.city}。",
            )
            state.state = PlanningState.SEARCHING_PARALLEL
            logger.info(f"[{self.name}] using preferred destination {selected.city}")
            return state

        scored: list[tuple[float, Destination]] = []
        for item in DOMESTIC_DESTINATIONS:
            destination = Destination(**item)
            score = self._score_destination(
                destination,
                pref.budget,
                pref.travel_style.value,
                pref.start_date,
                pref.interests,
            )
            scored.append((score, destination))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top3 = [item[1] for item in scored[:3]]
        selected = top3[0]
        reasoning = f"综合预算、出行风格、季节和兴趣后，优先推荐 {selected.city}。"

        state.destination_rec = DestinationRecommendation(destinations=top3, selected=selected, reasoning=reasoning)
        state.state = PlanningState.SEARCHING_PARALLEL
        logger.info(f"[{self.name}] selected {selected.city}")
        return state

    @staticmethod
    def _score_destination(
        dest: Destination,
        budget: float,
        style: str,
        start_date: str,
        interests: list[str],
    ) -> float:
        score = 0.0

        cost_budget_map = {"low": 5000, "medium": 9000, "high": 14000}
        estimated_cost = cost_budget_map.get(dest.cost_level, 9000)
        if budget >= estimated_cost:
            score += 30
        elif budget >= estimated_cost * 0.75:
            score += 15

        score += dest.safety_score * 3

        try:
            month = datetime.strptime(start_date, "%Y-%m-%d").month
        except (ValueError, TypeError):
            month = 5

        season_map = {
            12: "winter", 1: "winter", 2: "winter",
            3: "spring", 4: "spring", 5: "spring",
            6: "summer", 7: "summer", 8: "summer",
            9: "autumn", 10: "autumn", 11: "autumn",
        }
        current_season = season_map.get(month, "spring")
        if current_season in dest.best_season:
            score += 20

        style_pref = {
            "budget": {"cost": "low", "bonus": {"重庆", "成都", "西安"}},
            "comfort": {"cost": "medium", "bonus": {"杭州", "厦门", "北京"}},
            "luxury": {"cost": "high", "bonus": {"上海", "三亚"}},
            "adventure": {"cost": "medium", "bonus": {"重庆", "厦门"}},
            "cultural": {"cost": "medium", "bonus": {"北京", "西安"}},
            "relaxation": {"cost": "medium", "bonus": {"杭州", "厦门", "三亚"}},
        }
        pref = style_pref.get(style, {"cost": "medium", "bonus": set()})
        if pref["cost"] == dest.cost_level:
            score += 15
        if dest.city in pref["bonus"]:
            score += 8

        interest_bonus_map = {
            "美食": {"成都", "重庆", "西安", "北京"},
            "历史人文": {"北京", "西安"},
            "艺术": {"上海", "北京", "杭州"},
            "自然": {"杭州", "厦门", "三亚"},
            "购物": {"上海", "北京"},
            "拍照": {"重庆", "杭州", "上海", "厦门"},
            "休闲": {"成都", "厦门", "三亚"},
        }
        for interest in interests:
            if dest.city in interest_bonus_map.get(interest, set()):
                score += 4

        return score

    @staticmethod
    def _resolve_preferred_destination(city_name: str) -> Destination:
        normalized = city_name.strip().lower().removesuffix("市")
        for item in DOMESTIC_DESTINATIONS:
            if item["city"].strip().lower().removesuffix("市") == normalized:
                return Destination(**item)

        return Destination(
            city=city_name.strip(),
            country="中国",
            description="使用你指定的目的地，后续将直接基于该城市查询机酒和行程数据。",
            best_season="all",
            visa_required=False,
            safety_score=8.5,
            cost_level="medium",
            highlights=["按指定城市继续规划"],
        )
