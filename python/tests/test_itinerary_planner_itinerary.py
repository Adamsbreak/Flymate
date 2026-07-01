from __future__ import annotations

from langgraph_travel.cache import tool_cache
from langgraph_travel.planner.itinerary import plan_day, plan_itinerary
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


def test_plan_day_uses_hotel_anchor_for_first_stop_compactness():
    tool_cache.clear()

    def fake_search_activities(**kwargs):
        return [
            Activity(name="远处高分景点", rating=9.2, latitude=31.0, longitude=105.0, time_slot=kwargs["slot"]),
            Activity(name="酒店附近景点", rating=8.0, latitude=30.01, longitude=104.01, time_slot=kwargs["slot"]),
        ]

    result = plan_day(
        city="成都",
        day=1,
        interests=["景点"],
        pace="轻松",
        allowed_slots=["morning"],
        used_activity_keys=set(),
        preferences={"hotel_anchor": {"latitude": 30.0, "longitude": 104.0}},
        search_activities_fn=fake_search_activities,
        search_places_fn=lambda **kwargs: [],
    )

    assert result["activities"][0]["name"] == "酒店附近景点"
    assert result["activities"][0]["travel_distance_km"] > 0
    assert result["activities"][0]["travel_time_minutes"] > 0


def test_plan_day_reports_route_summary_for_compact_geo_day():
    tool_cache.clear()

    def fake_search_activities(**kwargs):
        slot = kwargs["slot"]
        if slot == "morning":
            return [
                Activity(
                    name="酒店附近早餐街",
                    district="锦江区",
                    rating=8.5,
                    latitude=30.000,
                    longitude=104.000,
                    time_slot=slot,
                )
            ]
        return [
            Activity(
                name="附近博物馆",
                district="锦江区",
                rating=8.3,
                latitude=30.010,
                longitude=104.010,
                time_slot=slot,
            )
        ]

    result = plan_day(
        city="成都",
        day=1,
        interests=["城市漫步"],
        pace="轻松",
        allowed_slots=["morning", "afternoon"],
        used_activity_keys=set(),
        preferences={},
        search_activities_fn=fake_search_activities,
        search_places_fn=lambda **kwargs: [],
    )

    assert result["main_area"] == "锦江区"
    assert result["route_summary"]["status"] == "ok"
    assert result["route_summary"]["coordinate_coverage"] == 1.0
    assert result["route_summary"]["compactness"] == "compact"
    assert result["route_summary"]["max_span_km"] > 0
    assert result["route_summary"]["total_travel_distance_km"] > 0
    assert result["route_summary"]["total_travel_time_minutes"] > 0
    assert result["route_summary"]["center"]["latitude"] == 30.005


def test_plan_itinerary_orchestrates_days_time_windows_and_dedupes():
    tool_cache.clear()
    calls = []

    def fake_search_activities(**kwargs):
        calls.append(kwargs)
        interest = (kwargs.get("interests") or [""])[0]
        slot = kwargs["slot"]
        return [
            Activity(
                name=f"{interest}-{slot}",
                address=f"{interest}-{slot}",
                rating=8.0,
                price=0,
                time_slot=slot,
            ),
            Activity(
                name="跨天重复景点",
                address="same",
                rating=7.0,
                price=0,
                time_slot=slot,
            ),
        ]

    result = plan_itinerary(
        city="成都",
        days=2,
        interests=["美食"],
        pace="轻松",
        hotel_area="春熙路",
        arrival_time="2026-07-10 13:00",
        return_time="2026-07-11 16:00",
        interest_brief={"source": "llm", "poi_queries": ["宽窄巷子"], "area_queries": ["锦江区"]},
        search_activities_fn=fake_search_activities,
        search_places_fn=lambda **kwargs: [],
    )

    assert result["raw"]["source"] == "llm_interest_amap_poi_rules"
    assert len(result["daily_plan"]) == 2
    assert [item["time_slot"] for item in result["daily_plan"][0]["activities"]] == ["evening"]
    assert [item["time_slot"] for item in result["daily_plan"][1]["activities"]] == ["morning"]
    assert result["daily_plan"][0]["notes"] == ["已考虑抵达时间：2026-07-10 13:00"]
    assert result["daily_plan"][1]["notes"] == ["已考虑返程时间：2026-07-11 16:00"]
    assert calls[0]["interests"] == ["春熙路"]
    assert calls[0]["area_keywords"] == ["春熙路", "锦江区"]


def test_plan_itinerary_preserves_must_include_when_interest_brief_expands_queries():
    tool_cache.clear()
    calls = []

    def fake_search_activities(**kwargs):
        calls.append(kwargs)
        query = (kwargs.get("interests") or [""])[0]
        return [Activity(name=query, rating=8.0, price=0, time_slot=kwargs["slot"])]

    result = plan_itinerary(
        city="成都",
        days=1,
        interests=["城市漫步"],
        pace="轻松",
        preferences={"itinerary_requirement": {"must_include": [{"name": "宽窄巷子"}]}},
        interest_brief={"source": "llm", "poi_queries": ["宽窄巷子附近小吃安静街区"]},
        search_activities_fn=fake_search_activities,
        search_places_fn=lambda **kwargs: [],
    )

    assert calls[0]["interests"] == ["宽窄巷子"]
    assert result["daily_plan"][0]["activities"][0]["name"] == "宽窄巷子"


def test_plan_itinerary_uses_rule_fallback_without_interest_brief():
    tool_cache.clear()

    result = plan_itinerary(
        city="成都",
        days=0,
        interests=[],
        pace="轻松",
        search_activities_fn=lambda **kwargs: [
            Activity(name=f"{kwargs['interests'][0]}-{kwargs['slot']}", price=0, time_slot=kwargs["slot"])
        ],
        search_places_fn=lambda **kwargs: [],
    )

    assert result["raw"]["source"] == "planner_rules"
    assert len(result["daily_plan"]) == 1
    assert result["daily_plan"][0]["activities"]
