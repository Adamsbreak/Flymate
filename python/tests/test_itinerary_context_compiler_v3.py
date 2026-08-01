from __future__ import annotations

from copy import deepcopy

from langgraph_travel.schemas import AgentOutput
from langgraph_travel.state import ContextCompiler, create_initial_state
from langgraph_travel.workflow import domestic_runners


def _itinerary_state():
    state = create_initial_state(
        "上海到长春三天，喜欢室内和步行，但不要走太远",
        {
            "intent": "full_plan",
            "constraints": {
                "departure_city": "上海",
                "destination_city": "长春",
                "start_date": "2026-08-03",
                "end_date": "2026-08-05",
                "days": 3,
                "nights": 2,
                "people_count": 2,
                "budget_total": 5000,
                "flight_only_constraint": "must not leak",
            },
        },
        user_id="u1",
    )
    state["requirements"]["constraints"] = deepcopy(
        state["request"]["structured"]["constraints"]
    )
    state["requirements"]["effective_preferences"] = {
        "interests": ["历史"],
        "pace": "slow",
        "avoid": ["人多"],
        "compact_route": True,
        "itinerary_requirement": {
            "themes": ["历史"],
            "environment": "indoor",
            "mobility_mode": "walking",
            "walking_tolerance": "low",
        },
        "hotel_requirement": {"ranking": {"prefer_quiet": True}},
        "flight_requirement": {"ranking": {"prefer_direct": True}},
    }
    state["requirements"]["preference_provenance"] = {
        "itinerary.environment": [
            {"source": "long_term", "preference_id": 5}
        ],
        "itinerary_requirement.mobility_mode": {"source": "current_turn"},
        "hotel.quiet": [{"source": "long_term", "preference_id": 6}],
    }
    state["requirements"]["preference_snapshot_version"] = "11"
    state["flight"]["data"] = {
        "selected_candidate_id": "flight_002",
        "selected_total_price": 2200,
        "candidates": [
            {
                "candidate_id": "flight_001",
                "outbound": {"arrival_time": "2026-08-03T20:00:00"},
                "return": {"departure_time": "2026-08-05T08:00:00"},
            },
            {
                "candidate_id": "flight_002",
                "outbound": {"arrival_time": "2026-08-03T09:00:00"},
                "return": {"departure_time": "2026-08-05T18:00:00"},
            },
        ],
        "provider_results": {"must": "not leak"},
    }
    state["hotel"]["data"] = {
        "recommended_area": "人民广场",
        "selected_hotel_id": "hotel_002",
        "selected_hotel": {
            "name": "全季人民广场店",
            "latitude": 43.89,
            "longitude": 125.32,
        },
        "hotel_anchor": {
            "name": "全季人民广场店",
            "latitude": 43.89,
            "longitude": 125.32,
        },
        "candidates": [
            {"hotel_id": "hotel_001", "hotel": {"name": "其他酒店"}},
            {"hotel_id": "hotel_002", "hotel": {"name": "全季人民广场店"}},
        ],
        "rejected_candidates": [{"must": "not leak"}],
    }
    return state


def test_itinerary_context_keeps_only_selected_dependencies() -> None:
    state = _itinerary_state()
    original = deepcopy(state)

    payload = ContextCompiler().for_itinerary(
        state,
        phase="finalize",
        task={"goal": "生成最终行程"},
    ).to_agent_input()

    assert payload["constraints"] == {
        "destination_city": "长春",
        "start_date": "2026-08-03",
        "end_date": "2026-08-05",
        "days": 3,
        "people_count": 2,
        "budget_total": 5000.0,
        "currency": "CNY",
    }
    assert set(payload["preferences"]) == {
        "interests",
        "itinerary_requirement",
        "pace",
        "avoid",
        "compact_route",
    }
    assert payload["flight_summary"]["selected_candidate_id"] == "flight_002"
    assert [
        item["candidate_id"] for item in payload["flight_summary"]["candidates"]
    ] == ["flight_002"]
    assert payload["hotel_summary"]["selected_hotel_id"] == "hotel_002"
    assert [
        item["hotel_id"] for item in payload["hotel_summary"]["candidates"]
    ] == ["hotel_002"]
    assert "provider_results" not in payload["flight_summary"]
    assert "rejected_candidates" not in payload["hotel_summary"]
    assert set(payload["preference_provenance"]) == {
        "itinerary.environment",
        "itinerary_requirement.mobility_mode",
    }
    assert payload["preference_snapshot_version"] == "11"
    assert state == original


class CapturingItineraryAgent:
    def __init__(self) -> None:
        self.context = None

    def run(self, context: dict) -> AgentOutput:
        self.context = context
        return AgentOutput(
            agent="ItineraryAgent",
            status="success",
            output_type="itinerary_plan",
            summary="captured",
        )


def test_domestic_itinerary_runner_passes_compiled_context() -> None:
    agent = CapturingItineraryAgent()
    state = _itinerary_state()

    result = domestic_runners(itinerary_agent=agent).itinerary(state, "finalize")

    assert result["status"] == "ready"
    assert agent.context is not None
    assert set(agent.context) == {
        "constraints",
        "preferences",
        "flight_summary",
        "hotel_summary",
        "preference_provenance",
        "preference_snapshot_version",
        "task",
        "phase",
    }
    assert "hotel_requirement" not in agent.context["preferences"]
    assert "flight_requirement" not in agent.context["preferences"]
