from __future__ import annotations

from langgraph_travel import plan_from_request
from langgraph_travel.adapters.domestic import DomesticFlightAPIAdapter, DomesticHotelAPIAdapter, DomesticItineraryAPIAdapter
from langgraph_travel.agents.critic_agent import CriticAgent
from langgraph_travel.agents.context_parser import ContextParser
from langgraph_travel.agents.hotel_agent import HotelAgent
from langgraph_travel.agents.itinerary_agent import ItineraryAgent
from langgraph_travel.cache import tool_cache
from langgraph_travel.graph import LangGraphTravelAgent, build_final_response
from langgraph_travel.plan_assembler import PlanAssembler
from langgraph_travel.revision_router import RevisionRouter
from langgraph_travel.schemas import Proposal, RevisionTask, TravelPlanState
from langgraph_travel.scoring import estimate_budget, rank_hotels, rank_round_trip_flights
from langgraph_travel.state import ContextBuilder, StateManager
from config.settings import settings
from models.schemas import Flight, Hotel


REQUEST = "我想从武汉去成都玩4天，预算5000，两个人，想住市中心，喜欢美食和城市漫步，不想太赶。"


def _flight(no: str, price: float, hour: int = 9) -> Flight:
    return Flight(
        airline="测试航司",
        flight_no=no,
        departure_city="武汉",
        arrival_city="成都",
        departure_time=f"2026-05-01T{hour:02d}:00",
        arrival_time=f"2026-05-01T{hour + 2:02d}:00",
        price=price,
        duration_hours=2.0,
        stops=0,
    )


def _hotel(name: str, price: float, distance: float) -> Hotel:
    return Hotel(
        name=name,
        city="成都",
        district="中心城区",
        address="成都市中心",
        star_rating=4.0,
        user_rating=8.8,
        price_per_night=price,
        distance_to_center_km=distance,
    )


def test_context_parser_initial_and_update():
    parser = ContextParser()
    initial = parser.parse(REQUEST, {"start_date": "2026-05-01", "end_date": "2026-05-04"})
    assert initial.event_type == "new_trip_request"
    assert initial.parsed_constraints["departure_city"] == "武汉"
    assert initial.parsed_constraints["destination_city"] == "成都"
    assert initial.parsed_constraints["budget_total"] == 5000
    assert "HotelAgent" in initial.affected_agents

    update = parser.parse("预算改成4000，酒店便宜点。")
    assert update.event_type == "constraint_update"
    assert any(item["field"] == "constraints.budget_total" for item in update.updates)
    assert "HotelAgent" in update.affected_agents


def test_context_parser_day_ordinal_does_not_override_trip_length():
    parser = ContextParser()

    update = parser.parse("第二天别太累，路线紧凑一点")

    assert update.event_type == "constraint_update"
    assert all(item["field"] != "constraints.days" for item in update.updates)
    assert "days" not in update.parsed_constraints


def test_state_manager_and_context_builder():
    parser = ContextParser()
    manager = StateManager()
    state = manager.apply_event(
        TravelPlanState(),
        parser.parse(REQUEST, {"start_date": "2026-05-01", "end_date": "2026-05-04"}),
    )
    assert state.agent_states["flight"].stale is True
    assert state.active.constraints.people_count == 2

    proposal = Proposal(
        from_agent="FlightAgent",
        target_state="flight_state",
        proposal_type="select_flight_candidate",
        patch={"selected_candidate_id": "flight_001"},
    )
    state.working.proposals.append(proposal)
    state = manager.apply_submitted_proposals(state)
    assert state.meta.state_version == 1
    assert state.active.current_plan["flight_state"]["selected_candidate_id"] == "flight_001"

    context = ContextBuilder().build(state, "hotel")
    assert context["constraints"]["destination_city"] == "成都"


def test_pace_update_is_persisted_and_passed_to_itinerary_agent():
    parser = ContextParser()
    manager = StateManager()
    state = manager.apply_event(
        TravelPlanState(),
        parser.parse(
            "我想从武汉去成都玩3天，预算5000，两个人。",
            {"start_date": "2026-05-01", "end_date": "2026-05-03"},
        ),
    )

    state.revision_round = state.max_revision_rounds
    updated = manager.apply_event(state, parser.parse("行程改成轻松一点"))
    assert updated.active.preferences.pace == "轻松"
    assert updated.agent_states["itinerary"].stale is True
    assert updated.revision_round == 0

    captured = {}

    class FakeItineraryAdapter:
        def generate_itinerary(self, **kwargs):
            captured.update(kwargs)
            return {"daily_plan": [{"day": 1, "activities": [], "notes": [], "pace": kwargs["pace"]}], "raw": {}}

    output = ItineraryAgent(adapter=FakeItineraryAdapter()).run(ContextBuilder().build(updated, "itinerary"))
    assert captured["pace"] == "轻松"
    assert output.proposals[0].patch["daily_plan"][0]["pace"] == "轻松"


def test_itinerary_agent_consumes_itinerary_requirement_and_revision_task():
    parser = ContextParser()
    manager = StateManager()
    state = manager.apply_event(
        TravelPlanState(),
        parser.parse(
            "我想从武汉去成都玩3天，预算5000，两个人，想去宽窄巷子，第二天想去周边古镇，傍晚看夜景。",
            {"start_date": "2026-05-01", "end_date": "2026-05-03"},
        ),
    )
    state.working.revision_tasks = [
        RevisionTask(
            target_agent="itinerary",
            goal="Revise itinerary to satisfy activity_density.",
            constraints=["第 1 天行程偏满。"],
            allowed_changes=["itinerary_state"],
        )
    ]
    captured = {}

    class FakeItineraryAdapter:
        def generate_itinerary(self, **kwargs):
            captured.update(kwargs)
            return {
                "daily_plan": [
                    {
                        "day": 1,
                        "activities": [
                            {"name": "宽窄巷子", "time_slot": "morning", "price": 20, "travel_from_prev_minutes": 10}
                        ],
                    }
                ],
                "raw": {},
            }

    output = ItineraryAgent(adapter=FakeItineraryAdapter()).run(ContextBuilder().build(state, "itinerary"))
    patch = output.proposals[0].patch

    assert "宽窄巷子" in captured["interests"]
    assert "周边古镇" in captured["interests"]
    assert captured["pace"] == "轻松"
    assert captured["preferences"]["revision_task"]["goal"] == "Revise itinerary to satisfy activity_density."
    assert captured["preferences"]["avoid"] == ["太赶"]
    assert patch["estimated_ticket_cost"] == 40
    assert patch["estimated_local_transport_cost"] == 30
    assert patch["estimated_food_cost"] == 160
    assert patch["cost_estimate_quality"]["tickets"] == "provider_price"
    assert patch["cost_estimate_quality"]["local_transport"] == "route_minutes_estimate"
    assert patch["cost_estimate_quality"]["food"] == "rule_of_thumb_by_daypart"


def test_itinerary_agent_estimates_local_transport_without_route_minutes():
    class FakeItineraryAdapter:
        def generate_itinerary(self, **kwargs):
            return {
                "daily_plan": [
                    {"day": 1, "activities": [{"name": "A", "time_slot": "morning", "price": 0}]},
                    {"day": 2, "activities": []},
                    {"day": 3, "activities": [{"name": "B", "time_slot": "evening", "price": 0}]},
                ],
                "raw": {},
            }

    context = {
        "constraints": {"destination_city": "成都", "days": 3, "people_count": 2},
        "preferences": {"interests": ["景点"]},
        "hotel_summary": {},
        "flight_summary": {},
        "task": {},
    }

    output = ItineraryAgent(adapter=FakeItineraryAdapter()).run(context)
    patch = output.proposals[0].patch

    assert patch["estimated_local_transport_cost"] == 180
    assert patch["cost_estimate_quality"]["local_transport"] == "rule_of_thumb_by_active_day"


def test_hotel_agent_exposes_selected_hotel_anchor():
    class FakeHotelAdapter:
        def search_hotels(self, **kwargs):
            hotel = _hotel("中心酒店", 420, 1.0).model_copy(update={"latitude": 30.01, "longitude": 104.01})
            return {"hotels": [hotel], "provider_result": {"status": "ok"}}

    context = {
        "constraints": {
            "destination_city": "成都",
            "start_date": "2026-05-01",
            "end_date": "2026-05-03",
            "people_count": 2,
            "budget_total": 5000,
        },
        "preferences": {},
    }

    output = HotelAgent(adapter=FakeHotelAdapter()).run(context)
    patch = output.proposals[0].patch

    assert patch["selected_hotel"]["name"] == "中心酒店"
    assert patch["hotel_anchor"] == {
        "name": "中心酒店",
        "address": "成都市中心",
        "district": "中心城区",
        "latitude": 30.01,
        "longitude": 104.01,
    }


def test_itinerary_agent_passes_hotel_anchor_to_adapter_preferences():
    captured = {}

    class FakeItineraryAdapter:
        def generate_itinerary(self, **kwargs):
            captured.update(kwargs)
            return {"daily_plan": [{"day": 1, "activities": [], "notes": []}], "raw": {}}

    context = {
        "constraints": {"destination_city": "成都", "days": 1, "people_count": 2},
        "preferences": {"interests": ["美食"]},
        "hotel_summary": {
            "recommended_area": "锦江区",
            "selected_hotel_id": "hotel_001",
            "candidates": [
                {
                    "hotel_id": "hotel_001",
                    "hotel": {
                        "name": "中心酒店",
                        "address": "成都市中心",
                        "district": "锦江区",
                        "latitude": 30.01,
                        "longitude": 104.01,
                    },
                }
            ],
        },
        "flight_summary": {},
        "task": {},
    }

    ItineraryAgent(adapter=FakeItineraryAdapter()).run(context)

    assert captured["hotel_area"] == "锦江区"
    assert captured["preferences"]["hotel_anchor"] == {
        "latitude": 30.01,
        "longitude": 104.01,
        "name": "中心酒店",
        "address": "成都市中心",
        "district": "锦江区",
    }


def test_itinerary_agent_compacts_route_when_critic_flags_spread_day():
    captured = {}

    class FakeItineraryAdapter:
        def generate_itinerary(self, **kwargs):
            captured.update(kwargs)
            return {"daily_plan": [{"day": 1, "activities": [], "notes": []}], "raw": {}}

    context = {
        "constraints": {"destination_city": "成都", "days": 1, "people_count": 2},
        "preferences": {"interests": ["景点"]},
        "hotel_summary": {"recommended_area": "锦江区"},
        "flight_summary": {},
        "task": {
            "goal": "Revise itinerary to satisfy route_compactness.",
            "constraints": ["第 2 天行程点跨度过大，建议按同一区域或住处附近重新收拢。"],
            "allowed_changes": ["itinerary_state"],
        },
    }

    ItineraryAgent(adapter=FakeItineraryAdapter()).run(context)

    assert captured["pace"] == "轻松"
    assert captured["preferences"]["compact_route"] is True
    assert "跨区折返" in captured["preferences"]["avoid"]


def test_update_with_unchanged_structured_context_does_not_rerun_flight():
    parser = ContextParser()
    manager = StateManager()
    structured = {
        "preferred_destination": "成都",
        "start_date": "2026-05-01",
        "end_date": "2026-05-03",
    }
    state = manager.apply_event(
        TravelPlanState(),
        parser.parse("我想从武汉去成都玩3天，预算5000，两个人。", structured),
    )
    for agent_state in state.agent_states.values():
        agent_state.stale = False

    updated = manager.apply_event(state, parser.parse("预算改成4000，酒店便宜点。", structured))

    changed_fields = updated.history_summary.important_user_updates[-1]["changed_fields"]
    assert "constraints.budget_total" in changed_fields
    assert "constraints.destination_city" not in changed_fields
    assert "constraints.start_date" not in changed_fields
    assert "constraints.end_date" not in changed_fields
    assert updated.agent_states["flight"].stale is False
    assert updated.agent_states["hotel"].stale is True


def test_scoring_functions_are_stable():
    ranked_flights = rank_round_trip_flights([_flight("A1", 700), _flight("A2", 1200)], [_flight("B1", 600)], 2, 5000)
    assert ranked_flights[0]["candidate_id"] == "flight_001"
    assert ranked_flights[0]["total_price"] > 0

    ranked_hotels = rank_hotels([_hotel("中心酒店", 420, 1.0), _hotel("远郊酒店", 260, 8.0)], 500, {"hotel_preference": "市中心"})
    assert ranked_hotels[0]["final_score"] >= ranked_hotels[1]["final_score"]

    budget = estimate_budget(5000, 2, 4, 3, {"selected_total_price": 2000}, {"selected_total_price": 1200}, {})
    assert budget["status"] in {"within_budget", "over_budget"}

    explicit_zero = estimate_budget(
        5000,
        2,
        4,
        3,
        {"selected_total_price": 2000},
        {"selected_total_price": 1200},
        {
            "estimated_ticket_cost": 0,
            "estimated_local_transport_cost": 0,
            "estimated_food_cost": 0,
        },
    )
    assert explicit_zero["breakdown"]["tickets"] == 0
    assert explicit_zero["breakdown"]["local_transport"] == 0
    assert explicit_zero["breakdown"]["food"] == 0


def test_hotel_requirement_routes_search_filters_and_ranking():
    parser = ContextParser()
    message = "我想住在天津市区的汉庭酒店，希望离地铁站近一点，开业或者装修日期在2025年以后的，到市区坐地铁的时间不要超过30分钟。"
    event = parser.parse(message, {"preferred_destination": "天津", "start_date": "2026-07-01", "end_date": "2026-07-04"})
    requirement = event.preferences["hotel_requirement"]

    assert requirement["api_search"]["keywords"] == ["汉庭"]
    assert requirement["api_search"]["poi_name"] == "天津市区"
    assert requirement["filters"]["require_brand_match"] is True
    assert requirement["filters"]["renovated_after"] == 2025
    assert requirement["filters"]["max_anchor_distance_km"] == 13.5
    assert requirement["ranking"]["prefer_subway_access"] is True

    accepted = Hotel(
        name="汉庭天津市中心酒店",
        city="天津",
        brand_name="汉庭",
        price_per_night=260,
        distance_to_center_km=5.0,
        renovation_year=2025,
    )
    remote = Hotel(
        name="汉庭天津宝坻酒店",
        city="天津",
        brand_name="汉庭",
        price_per_night=180,
        distance_to_center_km=70.0,
        renovation_year=2025,
    )
    old = Hotel(
        name="汉庭天津火车站酒店",
        city="天津",
        brand_name="汉庭",
        price_per_night=260,
        distance_to_center_km=6.0,
        renovation_year=2018,
    )
    ranked, rejected = rank_hotels([remote, old, accepted], 400, event.preferences, return_rejected=True)
    assert [item["hotel"]["name"] for item in ranked] == ["汉庭天津市中心酒店"]
    assert {item["hotel"]["name"] for item in rejected} == {"汉庭天津宝坻酒店", "汉庭天津火车站酒店"}


def test_langgraph_initial_and_partial_replan(monkeypatch):
    call_counts = {"flight": 0, "hotel": 0}
    itinerary_hotel_areas = []

    def fake_flights(self, **kwargs):
        call_counts["flight"] += 1
        return {
            "outbound": [_flight("A1", 300)],
            "return": [_flight("B1", 300)],
            "provider_results": {"outbound": {"status": "ok"}, "return": {"status": "ok"}},
        }

    def fake_hotels(self, **kwargs):
        call_counts["hotel"] += 1
        if call_counts["hotel"] > 1:
            cheap = _hotel("budget_hotel", 260, 2.0).model_copy(update={"district": "budget_area"})
            return {"hotels": [cheap], "provider_result": {"status": "ok"}}
        return {"hotels": [_hotel("中心酒店", 420, 1.0), _hotel("便宜酒店", 260, 2.0)], "provider_result": {"status": "ok"}}

    def fake_itinerary(self, **kwargs):
        itinerary_hotel_areas.append(kwargs.get("hotel_area"))
        return {
            "daily_plan": [
                {"day": 1, "city": "成都", "main_area": "市中心", "activities": [], "notes": []},
                {"day": 2, "city": "成都", "main_area": "宽窄巷子", "activities": [], "notes": []},
            ],
            "raw": {},
        }

    monkeypatch.setattr(DomesticFlightAPIAdapter, "search_round_trip_flights", fake_flights)
    monkeypatch.setattr(DomesticHotelAPIAdapter, "search_hotels", fake_hotels)
    monkeypatch.setattr(DomesticItineraryAPIAdapter, "generate_itinerary", fake_itinerary)

    state = plan_from_request(REQUEST, {"start_date": "2026-05-01", "end_date": "2026-05-04"})
    assert state.final_response["summary"].startswith("武汉出发")
    assert state.final_response["status"] == "ready"
    assert state.final_response["data_quality"] in {"verified", "partial"}
    assert state.active.current_plan["flight_state"]["selected_candidate_id"] == "flight_001"
    initial_output_count = len(state.working.agent_outputs)
    initial_flight_calls = call_counts["flight"]
    initial_hotel_calls = call_counts["hotel"]

    updated = plan_from_request("预算改成4000，酒店便宜点。", existing_state=state)
    new_outputs = updated.working.agent_outputs[initial_output_count:]
    assert "FlightAgent" not in [item.agent for item in new_outputs]
    assert {"HotelAgent", "ItineraryAgent", "CriticAgent"}.issubset({item.agent for item in new_outputs})
    assert call_counts["flight"] == initial_flight_calls
    assert call_counts["hotel"] > initial_hotel_calls
    assert itinerary_hotel_areas[-1] == "budget_area"


def test_langgraph_smoke_with_real_adapters_and_mock_providers(monkeypatch):
    monkeypatch.setattr(settings, "FLIGHT_PROVIDER", "mock")
    monkeypatch.setattr(settings, "HOTEL_PROVIDER", "mock")
    monkeypatch.setattr(settings, "MAPS_PROVIDER", "mock")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "mock")
    monkeypatch.setattr(settings, "ALLOW_MOCK_FALLBACK", True)
    tool_cache.clear()

    state = plan_from_request(
        "我想从武汉去成都玩3天，预算10000，两个人，想住市中心，喜欢美食和城市漫步，不想太赶。",
        {"start_date": "2026-07-10", "end_date": "2026-07-12"},
    )
    response = state.final_response
    assert response["status"] in {"ready", "best_effort"}
    assert response["summary"].startswith("武汉出发")
    assert response["data_quality"] in {"verified", "partial", "best_effort"}
    assert "next_actions" in response
    assert len(state.active.current_plan["flight_state"]["candidates"]) > 0
    assert len(state.active.current_plan["hotel_state"]["candidates"]) > 0
    assert len(response["daily_plan"]) == 3
    assert state.active.pending_tasks == []
    assert state.working.revision_tasks == []


def _state_with_plan(flights=None, hotels=None, itinerary=None, budget=5000) -> TravelPlanState:
    state = TravelPlanState()
    state.active.constraints.departure_city = "武汉"
    state.active.constraints.destination_city = "成都"
    state.active.constraints.start_date = "2026-05-01"
    state.active.constraints.end_date = "2026-05-04"
    state.active.constraints.days = 4
    state.active.constraints.nights = 3
    state.active.constraints.people_count = 2
    state.active.constraints.budget_total = budget
    state.active.current_plan["flight_state"] = {"candidates": flights or []}
    state.active.current_plan["hotel_state"] = {"candidates": hotels or [], "provider_result": {"status": "ok"}}
    state.active.current_plan["itinerary_state"] = itinerary or {
        "daily_plan": [{"day": 1, "activities": []}],
        "estimated_ticket_cost": 200,
        "estimated_local_transport_cost": 100,
        "estimated_food_cost": 300,
        "raw": {"source": "test"},
    }
    return state


def _flight_candidate(cid: str, total: float, score: float = 1.0, hour: int = 9) -> dict:
    return {
        "candidate_id": cid,
        "total_price": total,
        "score": score,
        "outbound": _flight(f"{cid}O", total / 4, hour).model_dump(),
        "return": _flight(f"{cid}R", total / 4, 16).model_dump(),
    }


def _hotel_candidate(cid: str, price: float, score: float = 80, status: str = "verified_recommendable", distance: float = 1.0) -> dict:
    hotel = _hotel(f"{cid}酒店", price, distance).model_dump()
    hotel.update({"latitude": 30.0, "longitude": 104.0, "provider": "flyai"})
    return {
        "hotel_id": cid,
        "hotel": hotel,
        "final_score": score,
        "candidate_status": status,
        "geo_verified": status not in {"flyai_geo_unverified", "no_verified_match"},
        "price_verified": price > 0,
        "distance_to_anchor_km": distance,
        "data_confidence": 92,
    }


def test_plan_assembler_generates_strategy_candidates():
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1800), _flight_candidate("flight_002", 1200), _flight_candidate("flight_003", 1600)],
        hotels=[_hotel_candidate("hotel_001", 800), _hotel_candidate("hotel_002", 400), _hotel_candidate("hotel_003", 600)],
    )
    assembly = PlanAssembler().assemble(state)
    assert 3 <= len(assembly["candidate_plans"]) <= 5
    assert len(assembly["candidate_plans"]) < 9
    for plan in assembly["candidate_plans"]:
        assert "budget" in plan
        assert "provider_status" in plan
        assert "evidence" in plan
        assert "missing_components" in plan


def test_critic_reranks_legal_candidates_not_first_only():
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1800, 1.0), _flight_candidate("flight_002", 1200, 1.2)],
        hotels=[_hotel_candidate("hotel_001", 900, 80), _hotel_candidate("hotel_002", 350, 88)],
        budget=5000,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]
    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]
    assert critic["decision"] == "accept"
    assert critic["ranking"]
    assert critic["selected_plan_id"] != "plan_default"


def test_budget_overrun_can_be_repaired_by_candidate_pool():
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 1200, 90), _hotel_candidate("hotel_002", 250, 75)],
        budget=3500,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]
    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]
    assert critic["decision"] == "accept"
    assert critic["selected_plan_id"] in {"plan_cheaper", "plan_hotel_alternative"}


def test_critic_routes_spread_itinerary_to_itinerary_revision():
    itinerary = {
        "daily_plan": [
            {"day": 1, "activities": []},
            {
                "day": 2,
                "activities": [{"name": "A", "time_slot": "afternoon"}, {"name": "B", "time_slot": "evening"}],
                "route_summary": {"status": "ok", "compactness": "spread", "max_span_km": 18.5, "coordinate_coverage": 1.0},
            },
            {"day": 3, "activities": []},
        ],
        "estimated_ticket_cost": 0,
        "estimated_local_transport_cost": 80,
        "estimated_food_cost": 300,
    }
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 400, 88)],
        itinerary=itinerary,
        budget=6000,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]

    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]
    tasks = RevisionRouter().route(state, critic)

    assert critic["decision"] == "revise"
    assert any(item["constraint_key"] == "route_compactness" for item in critic["violations"])
    assert tasks and tasks[0].target_agent == "itinerary"


def test_critic_uses_compact_route_summary_in_geo_score():
    compact_itinerary = {
        "daily_plan": [
            {"day": 1, "activities": []},
            {
                "day": 2,
                "activities": [{"name": "A", "time_slot": "afternoon"}, {"name": "B", "time_slot": "evening"}],
                "route_summary": {"status": "ok", "compactness": "compact", "max_span_km": 2.0, "coordinate_coverage": 1.0},
            },
            {"day": 3, "activities": []},
        ],
        "estimated_ticket_cost": 0,
        "estimated_local_transport_cost": 30,
        "estimated_food_cost": 300,
    }
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 400, 88, distance=1.0)],
        itinerary=compact_itinerary,
        budget=6000,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]

    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]

    assert critic["decision"] == "accept"
    assert critic["ranking"][0]["score_breakdown"]["geo_compactness"] >= 85


def test_all_candidates_fail_routes_revision_then_accepts_after_hotel_fix():
    bad = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 0, 20, status="geo_verified_price_missing")],
        budget=4000,
    )
    bad_assembly = PlanAssembler().assemble(bad)
    bad.active.candidate_plans = bad_assembly["candidate_plans"]
    bad_output = CriticAgent().run({"active": bad.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = bad_output.proposals[0].patch["critic_result"]
    tasks = RevisionRouter().route(bad, critic)
    assert critic["decision"] == "revise"
    assert tasks and tasks[0].target_agent == "hotel"

    fixed = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_002", 350, 88)],
        budget=4000,
    )
    fixed_assembly = PlanAssembler().assemble(fixed)
    fixed.active.candidate_plans = fixed_assembly["candidate_plans"]
    fixed_output = CriticAgent().run({"active": fixed.active.model_dump(), "revision_round": 1, "max_revision_rounds": 3})
    assert fixed_output.proposals[0].patch["critic_result"]["decision"] == "accept"


def test_repeated_critic_violation_degrades_without_second_identical_retry():
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 0, 20, status="geo_verified_price_missing")],
        budget=4000,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]

    manager = StateManager()
    graph_agent = LangGraphTravelAgent()
    first_output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    state = manager.write_agent_output(state, first_output)
    state = manager.apply_submitted_proposals(state)
    state = graph_agent._create_revision_tasks_from_critic(state)
    assert state.revision_round == 1
    assert state.working.revision_tasks

    second_output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": state.revision_round, "max_revision_rounds": 3})
    state = manager.write_agent_output(state, second_output)
    state = manager.apply_submitted_proposals(state)
    state = graph_agent._create_revision_tasks_from_critic(state)
    critic = state.active.current_plan["critic_state"]["critic_result"]
    assert critic["decision"] == "degrade"
    assert state.revision_round == 1
    assert state.working.revision_tasks == []
    assert "未改善" in critic["degradation"]["reason"]
    final_response = build_final_response(state)
    assert final_response["status"] == "best_effort"
    assert final_response["data_quality"] == "best_effort"
    assert final_response["degradation"]["failed_components"]
    assert final_response["next_actions"]


def test_repeated_route_compactness_violation_degrades_without_looping():
    itinerary = {
        "daily_plan": [
            {"day": 1, "activities": []},
            {
                "day": 2,
                "activities": [{"name": "A", "time_slot": "afternoon"}, {"name": "B", "time_slot": "evening"}],
                "route_summary": {"status": "ok", "compactness": "spread", "max_span_km": 18.5, "coordinate_coverage": 1.0},
            },
            {"day": 3, "activities": []},
        ],
        "estimated_ticket_cost": 0,
        "estimated_local_transport_cost": 80,
        "estimated_food_cost": 300,
    }
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 400, 88)],
        itinerary=itinerary,
        budget=6000,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]

    manager = StateManager()
    graph_agent = LangGraphTravelAgent()
    first_output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    state = manager.write_agent_output(state, first_output)
    state = manager.apply_submitted_proposals(state)
    state = graph_agent._create_revision_tasks_from_critic(state)

    assert state.revision_round == 1
    assert state.working.revision_tasks[0].target_agent == "itinerary"

    second_output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": state.revision_round, "max_revision_rounds": 3})
    state = manager.write_agent_output(state, second_output)
    state = manager.apply_submitted_proposals(state)
    state = graph_agent._create_revision_tasks_from_critic(state)
    critic = state.active.current_plan["critic_state"]["critic_result"]

    assert critic["decision"] == "degrade"
    assert "itinerary" in critic["degradation"]["failed_components"]
    assert state.revision_round == 1
    assert state.working.revision_tasks == []


def test_all_candidates_fail_after_three_rounds_degrades():
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 0, 20, status="no_verified_match")],
        budget=4000,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]
    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 3, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]
    assert critic["decision"] == "degrade"
    assert "hotel" in critic["degradation"]["failed_components"]


def test_returned_hotel_can_fail_validation_without_fallback():
    state = _state_with_plan(
        flights=[_flight_candidate("flight_001", 1200)],
        hotels=[_hotel_candidate("hotel_001", 400, 80, status="flyai_geo_unverified")],
        budget=4000,
    )
    assembly = PlanAssembler().assemble(state)
    state.active.candidate_plans = assembly["candidate_plans"]
    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]
    assert critic["decision"] == "revise"
    assert any(item["component"] == "hotel" for item in critic["violations"])


def test_missing_agent_result_marks_missing_component_and_revises():
    state = _state_with_plan(flights=[], hotels=[_hotel_candidate("hotel_001", 400)], budget=4000)
    assembly = PlanAssembler().assemble(state)
    assert "flight" in assembly["candidate_plans"][0]["missing_components"]
    state.active.candidate_plans = assembly["candidate_plans"]
    output = CriticAgent().run({"active": state.active.model_dump(), "revision_round": 0, "max_revision_rounds": 3})
    critic = output.proposals[0].patch["critic_result"]
    assert critic["decision"] == "revise"
    assert any(item["component"] == "flight" for item in critic["violations"])


def test_hotel_amap_fallback_enriches_price(monkeypatch):
    import langgraph_travel.adapters.domestic as domestic
    from tools.provider_result import ProviderResult

    def fake_amap_ready():
        return True

    def fake_geocode(address, city=""):
        return {"latitude": 30.0, "longitude": 104.0}

    def fake_places(query, city="", limit=5):
        return [{
            "name": "四川大学附近精选酒店",
            "address": "四川大学旁",
            "latitude": 30.001,
            "longitude": 104.001,
            "type": "住宿服务;宾馆酒店",
            "adname": "武侯区",
        }]

    calls = {"count": 0}

    def fake_search_hotels_with_result(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return ProviderResult(status="ok", provider="FlyAI", data=[
                Hotel(name="远处酒店", city="成都", price_per_night=300, distance_to_center_km=10.0, provider="flyai")
            ])
        return ProviderResult(status="ok", provider="FlyAI", data=[
            Hotel(name="四川大学附近精选酒店", city="成都", price_per_night=420, provider="flyai")
        ])

    monkeypatch.setattr(domestic, "amap_ready", fake_amap_ready)
    monkeypatch.setattr(domestic, "geocode_address_amap", fake_geocode)
    monkeypatch.setattr(domestic, "search_places", fake_places)
    monkeypatch.setattr(domestic, "search_hotels_with_result", fake_search_hotels_with_result)

    adapter = DomesticHotelAPIAdapter()
    result = adapter.search_hotels(
        city="成都",
        check_in="2026-07-01",
        check_out="2026-07-04",
        people_count=1,
        area_preference="四川大学",
        budget_per_night=500,
        preferences={"hotel_requirement": {"api_search": {"poi_name": "四川大学"}, "filters": {"max_anchor_distance_km": 3.0}}},
    )
    ranked = rank_hotels(result["hotels"], 500, {"hotel_requirement": {"api_search": {"poi_name": "四川大学"}, "filters": {"max_anchor_distance_km": 3.0}}})
    assert ranked[0]["candidate_status"] == "geo_verified_price_enriched"
    assert ranked[0]["price_verified"] is True


def test_hotel_amap_geo_only_is_alternative_not_selected(monkeypatch):
    import langgraph_travel.adapters.domestic as domestic
    from tools.provider_result import ProviderResult

    monkeypatch.setattr(domestic, "amap_ready", lambda: True)
    monkeypatch.setattr(domestic, "geocode_address_amap", lambda address, city="": {"latitude": 30.0, "longitude": 104.0})
    monkeypatch.setattr(domestic, "search_places", lambda query, city="", limit=5: [{
        "name": "四川大学旁无价酒店",
        "address": "四川大学旁",
        "latitude": 30.001,
        "longitude": 104.001,
        "type": "住宿服务;宾馆酒店",
    }])

    calls = {"count": 0}

    def fake_search_hotels_with_result(**kwargs):
        calls["count"] += 1
        return ProviderResult(status="ok", provider="FlyAI", data=[] if calls["count"] > 1 else [
            Hotel(name="远处酒店", city="成都", price_per_night=300, distance_to_center_km=10.0, provider="flyai")
        ])

    monkeypatch.setattr(domestic, "search_hotels_with_result", fake_search_hotels_with_result)

    adapter = DomesticHotelAPIAdapter()
    result = adapter.search_hotels(
        city="成都",
        check_in="2026-07-01",
        check_out="2026-07-04",
        people_count=1,
        area_preference="四川大学",
        budget_per_night=500,
        preferences={"hotel_requirement": {"api_search": {"poi_name": "四川大学"}, "filters": {"max_anchor_distance_km": 3.0}}},
    )
    ranked = rank_hotels(result["hotels"], 500, {"hotel_requirement": {"api_search": {"poi_name": "四川大学"}, "filters": {"max_anchor_distance_km": 3.0}}})
    assert ranked[0]["candidate_status"] == "geo_verified_price_missing"
    assert ranked[0]["price_verified"] is False
