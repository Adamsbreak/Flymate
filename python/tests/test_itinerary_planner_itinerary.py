from __future__ import annotations

from langgraph_travel.cache import tool_cache
from langgraph_travel.planner.itinerary import plan_day
from models.schemas import Activity


def test_plan_day_uses_retrieval_scoring_and_pace_limit():
    tool_cache.clear()

    def fake_search_activities(**kwargs):
        query = (kwargs.get("interests") or [""])[0]
        if query == "宽窄巷子":
            return [
                Activity(name="普通景点", rating=9.9, price=0, time_slot=kwargs["slot"]),
                Activity(name="宽窄巷子", rating=7.0, price=0, time_slot=kwargs["slot"]),
            ]
        return [Activity(name=f"{query}人多点", rating=9.0, price=0, time_slot=kwargs["slot"])]

    def fake_search_places(**kwargs):
        return []

    result = plan_day(
        city="成都",
        day=1,
        interests=["宽窄巷子", "城市漫步"],
        pace="轻松",
        allowed_slots=["morning", "afternoon", "evening"],
        used_activity_keys=set(),
        preferences={
            "avoid": ["人多"],
            "itinerary_requirement": {
                "pace": "slow",
                "must_include": [{"name": "宽窄巷子"}],
                "avoid": ["人多"],
            },
        },
        search_activities_fn=fake_search_activities,
        search_places_fn=fake_search_places,
    )

    names = [item["name"] for item in result["activities"]]
    assert names[0] == "宽窄巷子"
    assert len(names) <= 2
    assert all("人多" not in name for name in names)
    assert result["main_area"] == "成都"
    assert result["pace"] == "轻松"


def test_plan_day_uses_fallback_when_provider_pool_empty():
    tool_cache.clear()

    result = plan_day(
        city="成都",
        day=1,
        interests=["不存在"],
        pace="轻松",
        allowed_slots=["morning"],
        used_activity_keys=set(),
        search_activities_fn=lambda **kwargs: [],
        search_places_fn=lambda **kwargs: [{"name": "城市公园", "address": "A", "adname": "中心"}],
    )

    assert result["activities"][0]["name"] == "城市公园"
    assert result["activities"][0]["provider"] == "amap_place_fallback"
