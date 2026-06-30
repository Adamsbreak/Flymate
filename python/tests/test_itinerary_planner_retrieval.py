from __future__ import annotations

from langgraph_travel.cache import tool_cache
from langgraph_travel.planner.retrieval import activity_key, retrieve_fallback_activities, retrieve_slot_candidates
from models.schemas import Activity


def test_retrieve_slot_candidates_filters_used_and_avoid_terms():
    tool_cache.clear()

    def fake_search_activities(**kwargs):
        return [
            Activity(name="已用景点", address="A", provider="amap", time_slot=kwargs["slot"]),
            Activity(name="人多景点", address="B", provider="amap", time_slot=kwargs["slot"]),
            Activity(name="安静街区", address="C", provider="amap", time_slot=kwargs["slot"]),
        ]

    used = {activity_key(Activity(name="已用景点", address="A", provider="amap"))}

    candidates = retrieve_slot_candidates(
        city="成都",
        interests=["城市漫步"],
        slot="morning",
        used_activity_keys=used,
        avoid_terms=["人多"],
        search_activities_fn=fake_search_activities,
    )

    assert [item.name for item in candidates] == ["安静街区"]


def test_retrieve_fallback_activities_is_stable_and_filters_avoid():
    tool_cache.clear()

    def fake_search_places(**kwargs):
        return [
            {"name": "人多景区", "address": "B", "adname": "远郊"},
            {"name": "安静公园", "address": "A", "adname": "中心"},
            {"name": "城市博物馆", "address": "C", "adname": "中心"},
        ]

    first = retrieve_fallback_activities(
        city="成都",
        slot="morning",
        limit=2,
        avoid_terms=["人多"],
        search_places_fn=fake_search_places,
    )
    second = retrieve_fallback_activities(
        city="成都",
        slot="morning",
        limit=2,
        avoid_terms=["人多"],
        search_places_fn=fake_search_places,
    )

    assert [item.name for item in first] == [item.name for item in second]
    assert "人多景区" not in [item.name for item in first]
    assert all(item.provider == "amap_place_fallback" and item.time_slot == "morning" for item in first)
