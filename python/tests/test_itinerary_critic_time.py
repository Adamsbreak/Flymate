from __future__ import annotations

from langgraph_travel.adapters.domestic import DomesticItineraryAPIAdapter
from langgraph_travel.agents.critic_agent import CriticAgent
from langgraph_travel.cache import tool_cache
from langgraph_travel.plan_assembler import PlanAssembler
from langgraph_travel.planner.feasibility import allowed_slots_for_day, check_time_windows
from langgraph_travel.schemas import TravelPlanState
from models.schemas import Activity, Flight, Hotel


def _flight_candidate(candidate_id: str, return_departure: str = "2026-05-04T16:00:00") -> dict:
    return {
        "candidate_id": candidate_id,
        "total_price": 1200,
        "score": 1.0,
        "outbound": Flight(
            airline="Test Air",
            flight_no="TA100",
            departure_city="Hefei",
            arrival_city="Kunming",
            departure_time="2026-05-01T09:00:00",
            arrival_time="2026-05-01T11:30:00",
            price=600,
            duration_hours=2.5,
        ).model_dump(),
        "return": Flight(
            airline="Test Air",
            flight_no="TA101",
            departure_city="Kunming",
            arrival_city="Hefei",
            departure_time=return_departure,
            arrival_time="2026-05-04T09:55:00",
            price=600,
            duration_hours=2.5,
        ).model_dump(),
    }


def _hotel_candidate() -> dict:
    return {
        "hotel_id": "hotel_001",
        "hotel": Hotel(name="Center Hotel", city="Kunming", price_per_night=300).model_dump(),
        "final_score": 90,
        "candidate_status": "verified_recommendable",
        "geo_verified": True,
        "price_verified": True,
        "distance_to_anchor_km": 1.0,
        "data_confidence": 92,
    }


def _state_with_itinerary(itinerary: dict, return_departure: str = "2026-05-04T16:00:00") -> TravelPlanState:
    state = TravelPlanState()
    state.active.constraints.departure_city = "Hefei"
    state.active.constraints.destination_city = "Kunming"
    state.active.constraints.start_date = "2026-05-01"
    state.active.constraints.end_date = "2026-05-04"
    state.active.constraints.days = 4
    state.active.constraints.nights = 3
    state.active.constraints.people_count = 1
    state.active.constraints.budget_total = 5000
    state.active.current_plan["flight_state"] = {"candidates": [_flight_candidate("flight_001", return_departure)]}
    state.active.current_plan["hotel_state"] = {"candidates": [_hotel_candidate()], "provider_result": {"status": "ok"}}
    state.active.current_plan["itinerary_state"] = itinerary
    return state


def test_critic_rejects_itinerary_conflicting_with_return_flight():
    itinerary = {
        "daily_plan": [
            {"day": 1, "activities": []},
            {"day": 4, "activities": [{"name": "Museum", "time_slot": "morning", "duration_hours": 2}]},
        ],
        "estimated_ticket_cost": 100,
        "estimated_local_transport_cost": 100,
        "estimated_food_cost": 100,
        "raw": {"source": "test"},
    }
    state = _state_with_itinerary(itinerary, return_departure="2026-05-04T07:20:00")
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]

    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]

    assert critic["decision"] == "revise"
    assert any(item["type"] == "time_violation" and item["suggested_agent"] == "ItineraryAgent" for item in critic["violations"])


def test_feasibility_allowed_slots_match_arrival_and_return_boundaries():
    assert allowed_slots_for_day(1, 3, arrival_time="2026-05-01T09:00:00") == ["afternoon", "evening"]
    assert allowed_slots_for_day(1, 3, arrival_time="2026-05-01T13:00:00") == ["evening"]
    assert allowed_slots_for_day(1, 3, arrival_time="2026-05-01T18:00:00") == []
    assert allowed_slots_for_day(3, 3, return_time="2026-05-03T10:00:00") == []
    assert allowed_slots_for_day(3, 3, return_time="2026-05-03T15:00:00") == ["morning"]
    assert allowed_slots_for_day(3, 3, return_time="2026-05-03T22:00:00") == ["morning", "afternoon"]


def test_feasibility_and_critic_use_same_time_window_rules():
    daily_plan = [
        {"day": 1, "activities": [{"name": "Too Early", "time_slot": "morning", "duration_hours": 2}]},
        {"day": 2, "activities": [{"name": "Fine", "time_slot": "afternoon", "duration_hours": 2}]},
        {"day": 3, "activities": [{"name": "Too Late", "time_slot": "afternoon", "duration_hours": 2}]},
    ]
    windows = {"arrival_time": "2026-05-01T11:30:00", "return_time": "2026-05-03T15:00:00"}
    feasibility = check_time_windows(daily_plan, windows)

    assert [item["activity"] for item in feasibility["trimmed"]] == ["Too Early", "Too Late"]
    assert feasibility["daily_plan"][0]["activities"] == []
    assert feasibility["daily_plan"][-1]["activities"] == []

    plan = {
        "plan_id": "plan_test",
        "flight": {
            "outbound": {"arrival_time": windows["arrival_time"]},
            "return": {"departure_time": windows["return_time"]},
        },
        "itinerary": {"daily_plan": daily_plan},
    }
    critic_violations = CriticAgent()._time_window_violations(plan, daily_plan)

    assert [item.constraint_key for item in critic_violations] == [
        item["constraint_key"] for item in feasibility["violations"]
    ]


def test_itinerary_uses_llm_queries_then_amap_candidates_and_cuts_return_day(monkeypatch):
    import langgraph_travel.adapters.domestic as domestic

    seen_queries = []

    def fake_chat_completion(*args, **kwargs):
        return '{"themes":["lake"],"poi_queries":["Dianchi Lake","Yunnan Museum"],"area_queries":["Dianchi"]}'

    def fake_search_activities(city, interests=None, slot="", **kwargs):
        query = (interests or ["unknown"])[0]
        seen_queries.append((query, slot))
        return [
            Activity(
                name=f"{query}-{slot}",
                category="sightseeing",
                location=city,
                address=f"{city}-{query}-{slot}",
                duration_hours=2,
                price=0,
                time_slot=slot,
                provider="amap",
            )
        ]

    monkeypatch.setattr(domestic, "chat_completion", fake_chat_completion)
    monkeypatch.setattr(domestic, "search_activities", fake_search_activities)

    result = DomesticItineraryAPIAdapter().generate_itinerary(
        destination_city="Kunming",
        days=3,
        interests=["nature"],
        pace="轻松",
        arrival_time="2026-05-01T09:00:00",
        return_time="2026-05-03T07:20:00",
        preferences={"interests": ["nature"]},
    )

    assert result["raw"]["source"] == "llm_interest_amap_poi_rules"
    assert result["raw"]["interest_brief"]["poi_queries"][0] == "Dianchi Lake"
    assert any(query == "Dianchi Lake" for query, _slot in seen_queries)
    assert result["daily_plan"][-1]["activities"] == []


def test_itinerary_cuts_late_morning_return_day_before_fallback_places(monkeypatch):
    import langgraph_travel.adapters.domestic as domestic

    monkeypatch.setattr(domestic, "search_activities", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        domestic,
        "search_places",
        lambda *args, **kwargs: [{"name": "Fallback Museum", "address": "Center", "adname": "Core"}],
    )

    result = DomesticItineraryAPIAdapter().generate_itinerary(
        destination_city="Kunming",
        days=3,
        interests=["nature"],
        pace="轻松",
        return_time="2026-05-03T10:00:00",
        preferences={"interests": ["nature"]},
    )

    assert result["daily_plan"][-1]["activities"] == []


def test_itinerary_selects_deterministic_scored_candidates_not_provider_first(monkeypatch):
    import langgraph_travel.adapters.domestic as domestic

    def fake_search_activities(city, interests=None, slot="", **kwargs):
        query = (interests or [""])[0]
        if query == "宽窄巷子":
            return [
                Activity(name="普通街区", category="sightseeing", location=city, rating=7.0, price=50, time_slot=slot),
                Activity(name="宽窄巷子", category="sightseeing", location=city, rating=8.0, price=0, time_slot=slot),
            ]
        return [
            Activity(name=f"{query}人多景点", category="sightseeing", location=city, rating=9.9, price=0, time_slot=slot),
            Activity(name=f"{query}安静街区", category="sightseeing", location=city, rating=8.0, price=0, time_slot=slot),
        ]

    monkeypatch.setattr(domestic, "search_activities", fake_search_activities)

    result = DomesticItineraryAPIAdapter().generate_itinerary(
        destination_city="成都",
        days=1,
        interests=["宽窄巷子", "城市漫步"],
        pace="轻松",
        preferences={
            "avoid": ["人多"],
            "itinerary_requirement": {
                "pace": "slow",
                "must_include": [{"name": "宽窄巷子", "hard": True}],
                "avoid": ["人多"],
            },
        },
    )

    names = [item["name"] for item in result["daily_plan"][0]["activities"]]
    assert names[0] == "宽窄巷子"
    assert all("人多" not in name for name in names)
    assert len(names) <= 2


def test_itinerary_writes_travel_minutes_for_geo_compact_sequence(monkeypatch):
    import langgraph_travel.adapters.domestic as domestic

    tool_cache.clear()

    def fake_search_activities(city, interests=None, slot="", **kwargs):
        if slot == "morning":
            return [Activity(name="A", category="sightseeing", latitude=30.0, longitude=104.0, rating=9.0, time_slot=slot)]
        return [
            Activity(name="Far", category="sightseeing", latitude=31.0, longitude=105.0, rating=9.0, time_slot=slot),
            Activity(name="Near", category="sightseeing", latitude=30.01, longitude=104.01, rating=8.8, time_slot=slot),
        ]

    monkeypatch.setattr(domestic, "search_activities", fake_search_activities)

    result = DomesticItineraryAPIAdapter().generate_itinerary(
        destination_city="成都",
        days=1,
        interests=["景点"],
        pace="轻松",
        preferences={"itinerary_requirement": {"pace": "slow"}},
    )

    activities = result["daily_plan"][0]["activities"]
    assert [item["name"] for item in activities] == ["A", "Near"]
    assert activities[1]["travel_time_minutes"] > 0
