from __future__ import annotations

from copy import deepcopy

from langgraph_travel.schemas import AgentOutput
from langgraph_travel.state import ContextCompiler, create_initial_state
from langgraph_travel.workflow import domestic_runners


def _flight_state():
    state = create_initial_state(
        "从上海到长春，8月3日出发，优先东航上午直飞",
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
                "hotel_only_constraint": "must not leak",
            },
        },
        user_id="u1",
    )
    state["requirements"]["constraints"] = deepcopy(
        state["request"]["structured"]["constraints"]
    )
    state["requirements"]["effective_preferences"] = {
        "flight_preference": "上午出发",
        "flight_requirement": {
            "api_search": {"cabin_class": "economy"},
            "ranking": {
                "preferred_airlines": ["东方航空"],
                "prefer_direct": True,
                "departure_time_window": "morning",
            },
        },
        "hotel_requirement": {"ranking": {"prefer_quiet": True}},
        "itinerary_requirement": {"pace": "slow"},
    }
    state["requirements"]["preference_provenance"] = {
        "flight.airline": [{"source": "long_term", "preference_id": 3}],
        "flight_requirement.ranking.prefer_direct": {
            "source": "current_turn"
        },
        "hotel.quiet": [{"source": "long_term", "preference_id": 4}],
    }
    state["requirements"]["preference_snapshot_version"] = "9"
    return state


def test_flight_context_contains_only_flight_execution_inputs() -> None:
    state = _flight_state()
    original = deepcopy(state)

    context = ContextCompiler().for_flight(
        state,
        phase="search",
        task={"goal": "优先直飞"},
    )
    payload = context.to_agent_input()

    assert payload["constraints"] == {
        "departure_city": "上海",
        "destination_city": "长春",
        "start_date": "2026-08-03",
        "end_date": "2026-08-05",
        "people_count": 2,
        "budget_total": 5000.0,
        "currency": "CNY",
    }
    assert payload["preferences"]["flight_requirement"]["ranking"] == {
        "preferred_airlines": ["东方航空"],
        "prefer_direct": True,
        "departure_time_window": "morning",
    }
    assert set(payload["preference_provenance"]) == {
        "flight.airline",
        "flight_requirement.ranking.prefer_direct",
    }
    assert payload["preference_snapshot_version"] == "9"
    assert "days" not in payload["constraints"]
    assert "hotel_requirement" not in payload["preferences"]
    assert "itinerary_summary" not in payload
    assert state == original


class CapturingFlightAgent:
    def __init__(self) -> None:
        self.context = None

    def run(self, context: dict) -> AgentOutput:
        self.context = context
        return AgentOutput(
            agent="FlightAgent",
            status="success",
            output_type="flight_candidates",
            summary="captured",
        )


def test_domestic_flight_runner_passes_compiled_context() -> None:
    agent = CapturingFlightAgent()
    state = _flight_state()

    result = domestic_runners(flight_agent=agent).flight(state, "search")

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
    assert "hotel_summary" not in agent.context
    assert "hotel_requirement" not in agent.context["preferences"]
