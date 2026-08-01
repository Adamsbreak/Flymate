from __future__ import annotations

from copy import deepcopy

from langgraph_travel.schemas import AgentOutput
from langgraph_travel.state import ContextCompiler, create_initial_state
from langgraph_travel.workflow import domestic_runners


def _hotel_state():
    state = create_initial_state(
        "从上海到长春，住全季，行程慢一点",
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
                "unrelated_constraint": "must not leak",
            },
        },
        user_id="u1",
    )
    state["requirements"]["constraints"] = deepcopy(
        state["request"]["structured"]["constraints"]
    )
    state["requirements"]["effective_preferences"] = {
        "hotel_preference": "人民广场",
        "hotel_requirement": {
            "api_search": {"keywords": ["全季"]},
            "filters": {"brand_aliases": ["全季"]},
            "ranking": {"prefer_subway_access": True},
        },
        "pace": "slow",
        "itinerary_requirement": {"pace": "slow"},
        "flight_preference": "早班机",
    }
    state["requirements"]["preference_provenance"] = {
        "hotel.brand": [{"source": "long_term", "preference_id": 1}],
        "hotel_requirement.ranking.prefer_subway_access": {
            "source": "current_turn"
        },
        "itinerary.pace": [{"source": "long_term", "preference_id": 2}],
    }
    state["requirements"]["preference_snapshot_version"] = "7"
    return state


def test_hotel_context_contains_only_hotel_execution_inputs() -> None:
    state = _hotel_state()
    original = deepcopy(state)

    context = ContextCompiler().for_hotel(
        state,
        phase="search",
        task={"goal": "prefer a central hotel"},
    )
    payload = context.to_agent_input()

    assert payload["constraints"] == {
        "destination_city": "长春",
        "start_date": "2026-08-03",
        "end_date": "2026-08-05",
        "nights": 2,
        "people_count": 2,
        "budget_total": 5000.0,
        "currency": "CNY",
    }
    assert payload["preferences"] == {
        "hotel_preference": "人民广场",
        "hotel_requirement": {
            "api_search": {"keywords": ["全季"]},
            "filters": {"brand_aliases": ["全季"]},
            "ranking": {"prefer_subway_access": True},
        },
    }
    assert payload["preference_provenance"] == {
        "hotel.brand": [{"source": "long_term", "preference_id": 1}],
        "hotel_requirement.ranking.prefer_subway_access": {
            "source": "current_turn"
        },
    }
    assert payload["preference_snapshot_version"] == "7"
    assert payload["task"] == {"goal": "prefer a central hotel"}
    assert "departure_city" not in payload["constraints"]
    assert "itinerary_requirement" not in payload["preferences"]
    assert "flight_summary" not in payload
    assert state == original


class CapturingHotelAgent:
    def __init__(self) -> None:
        self.context = None

    def run(self, context: dict) -> AgentOutput:
        self.context = context
        return AgentOutput(
            agent="HotelAgent",
            status="success",
            output_type="hotel_candidates",
            summary="captured",
        )


def test_domestic_hotel_runner_passes_compiled_context_not_global_state() -> None:
    agent = CapturingHotelAgent()
    state = _hotel_state()
    state["review"]["revision_tasks"] = [
        {
            "task_id": "hotel_fix",
            "target_domain": "hotel",
            "reason": "酒店位置过远",
            "allowed_changes": ["hotel"],
            "forbidden_changes": ["flight"],
            "status": "pending",
        }
    ]

    result = domestic_runners(hotel_agent=agent).hotel(state, "revise")

    assert result["status"] == "ready"
    assert agent.context is not None
    assert set(agent.context) == {
        "constraints",
        "preferences",
        "preference_provenance",
        "preference_snapshot_version",
        "task",
        "phase",
    }
    assert agent.context["phase"] == "revise"
    assert agent.context["task"]["goal"] == "酒店位置过远"
    assert "itinerary_summary" not in agent.context
    assert "pace" not in agent.context["preferences"]
