from __future__ import annotations

from langgraph_travel.planner.scoring import activity_limit, avoid_activity, score_activity, select_activity
from models.schemas import Activity


def test_scoring_prefers_must_include_over_provider_order_and_rating():
    candidates = [
        Activity(name="普通高分景点", category="sightseeing", rating=10.0, price=0, time_slot="morning"),
        Activity(name="宽窄巷子", category="sightseeing", rating=7.0, price=50, time_slot="morning"),
    ]

    selected = select_activity(candidates, "morning", ["城市漫步"], ["宽窄巷子"])

    assert selected is not None
    assert selected.name == "宽窄巷子"


def test_scoring_prefers_exact_must_include_over_expanded_query_match():
    exact = Activity(name="宽窄巷子", category="sightseeing", rating=8.0, price=0, time_slot="morning")
    expanded = Activity(name="宽窄巷子 美食 小吃安静街区", category="sightseeing", rating=9.8, price=0, time_slot="morning")

    selected = select_activity([expanded, exact], "morning", ["宽窄巷子 美食 小吃"], ["宽窄巷子"])

    assert selected is not None
    assert selected.name == "宽窄巷子"


def test_scoring_penalizes_backtracking_when_coordinates_exist():
    previous = Activity(name="起点", latitude=30.0, longitude=104.0)
    near = Activity(name="Near", rating=8.8, latitude=30.01, longitude=104.01, time_slot="afternoon")
    far = Activity(name="Far", rating=9.0, latitude=31.0, longitude=105.0, time_slot="afternoon")

    assert score_activity(near, "afternoon", ["景点"], [], previous) > score_activity(far, "afternoon", ["景点"], [], previous)

    selected = select_activity([far, near], "afternoon", ["景点"], [], previous)
    assert selected is not None
    assert selected.name == "Near"
    assert selected.travel_time_minutes > 0


def test_scoring_prefers_activity_near_anchor_for_first_stop():
    near = Activity(name="Near anchor", rating=8.0, latitude=30.01, longitude=104.01, time_slot="morning")
    far = Activity(name="Far anchor", rating=8.5, latitude=31.0, longitude=105.0, time_slot="morning")
    anchors = [{"latitude": 30.0, "longitude": 104.0}]

    assert score_activity(near, "morning", ["景点"], [], anchors=anchors) > score_activity(
        far, "morning", ["景点"], [], anchors=anchors
    )

    selected = select_activity([far, near], "morning", ["景点"], [], anchors=anchors)
    assert selected is not None
    assert selected.name == "Near anchor"
    assert selected.travel_distance_km > 0
    assert selected.travel_time_minutes > 0


def test_compact_route_strengthens_previous_stop_distance_penalty():
    previous = Activity(name="Start", latitude=30.0, longitude=104.0)
    near = Activity(name="Near lower rating", rating=6.0, latitude=30.01, longitude=104.01, time_slot="afternoon")
    far = Activity(name="Far higher rating", rating=10.0, latitude=30.04, longitude=104.04, time_slot="afternoon")

    assert score_activity(far, "afternoon", ["景点"], [], previous) > score_activity(near, "afternoon", ["景点"], [], previous)
    assert score_activity(near, "afternoon", ["景点"], [], previous, compact_route=True) > score_activity(
        far, "afternoon", ["景点"], [], previous, compact_route=True
    )

    selected = select_activity([far, near], "afternoon", ["景点"], [], previous, compact_route=True)
    assert selected is not None
    assert selected.name == "Near lower rating"


def test_avoid_and_activity_limit_rules():
    assert avoid_activity(Activity(name="人多景点", category="sightseeing"), ["人多"]) is True
    assert activity_limit("轻松", {}) == 2
    assert activity_limit("紧凑", {}) == 4
    assert activity_limit("紧凑", {"party": {"kids": True}}) == 3
