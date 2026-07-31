from __future__ import annotations

from copy import deepcopy

from langgraph.graph import END, START, StateGraph

from langgraph_travel.state import assert_state_invariants, create_initial_state
from langgraph_travel.state.contracts import TravelGraphState
from langgraph_travel.state.invalidation import infer_affected_domains
from langgraph_travel.state.invariants import is_json_serializable
from langgraph_travel.state.reducers import merge_mapping


def test_initial_state_is_complete_and_serializable() -> None:
    state = create_initial_state("规划一次旅行")

    assert set(state) == {
        "meta",
        "conversation",
        "request",
        "requirements",
        "preference_memory",
        "control",
        "flight",
        "hotel",
        "itinerary",
        "plan",
        "review",
        "response",
        "events",
    }
    assert state["flight"]["status"] == "empty"
    assert state["hotel"]["status"] == "empty"
    assert state["itinerary"]["status"] == "empty"
    assert is_json_serializable(state)
    assert_state_invariants(state)


def test_requirement_merge_preserves_unrelated_values() -> None:
    current = {
        "constraints": {"destination_city": "上海", "budget_total": 8000},
        "preferences": {"hotel": {"stars": 4}, "pace": "slow"},
    }
    update = {"preferences": {"hotel": {"stars": 5}}}

    merged = merge_mapping(current, update)

    assert merged["constraints"] == current["constraints"]
    assert merged["preferences"]["hotel"]["stars"] == 5
    assert merged["preferences"]["pace"] == "slow"


def test_hotel_change_invalidates_hotel_and_itinerary_only() -> None:
    affected = infer_affected_domains({"preferences": {"hotel_preference": "五星级"}})
    assert affected == ["hotel", "itinerary"]


def test_parallel_domain_updates_do_not_collide() -> None:
    initial = create_initial_state()
    flight = deepcopy(initial["flight"])
    hotel = deepcopy(initial["hotel"])
    flight.update({"status": "ready", "version": 1, "summary": "flight ready"})
    hotel.update({"status": "ready", "version": 1, "summary": "hotel ready"})

    builder = StateGraph(TravelGraphState)
    builder.add_node("flight", lambda _state: {"flight": flight})
    builder.add_node("hotel", lambda _state: {"hotel": hotel})
    builder.add_edge(START, "flight")
    builder.add_edge(START, "hotel")
    builder.add_edge("flight", END)
    builder.add_edge("hotel", END)

    result = builder.compile().invoke(initial)

    assert result["flight"]["summary"] == "flight ready"
    assert result["hotel"]["summary"] == "hotel ready"
