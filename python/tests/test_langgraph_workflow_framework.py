from __future__ import annotations

from copy import deepcopy
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from langgraph_travel.state import assert_state_invariants, create_initial_state, create_turn_update
from langgraph_travel.state.contracts import ReviewState, TravelGraphState
from langgraph_travel.state.factory import empty_request
from langgraph_travel.workflow import AgentRunners, build_travel_graph, default_runners


def _recording_runners(calls: list[str], critic=None) -> AgentRunners:
    defaults = default_runners()

    def wrap(name: str, runner):
        def run(state: TravelGraphState, phase: str):
            calls.append(f"{name}:{phase}")
            return runner(state, phase)

        return run

    return AgentRunners(
        flight=wrap("flight", defaults.flight),
        hotel=wrap("hotel", defaults.hotel),
        itinerary=wrap("itinerary", defaults.itinerary),
        critic=critic or defaults.critic,
    )


def _full_plan_input(strategy: str = "poi_first") -> TravelGraphState:
    return create_initial_state(
        "北京出发去上海三天",
        {
            "intent": "full_plan",
            "strategy": strategy,
            "constraints": {
                "departure_city": "北京",
                "destination_city": "上海",
                "days": 3,
                "budget_total": 8000,
            },
        },
    )


def _follow_up(state: TravelGraphState, message: str, structured: dict[str, Any]) -> TravelGraphState:
    result = deepcopy(state)
    result["request"] = empty_request(message, structured)
    result["response"] = None
    return result


def test_poi_first_subgraph_runs_expected_order() -> None:
    calls: list[str] = []
    graph = build_travel_graph(runners=_recording_runners(calls))

    result = graph.invoke(_full_plan_input("poi_first"))

    assert calls == ["itinerary:draft", "hotel:search", "flight:search", "itinerary:finalize"]
    assert result["control"]["strategy"] == "poi_first"
    assert result["response"]["status"] == "completed"
    assert result["itinerary"]["version"] == 2
    assert_state_invariants(result)


def test_flight_first_subgraph_runs_expected_order() -> None:
    calls: list[str] = []
    graph = build_travel_graph(runners=_recording_runners(calls))

    result = graph.invoke(_full_plan_input("flight_first"))

    assert calls == ["flight:search", "itinerary:draft", "hotel:search", "itinerary:finalize"]
    assert result["control"]["strategy"] == "flight_first"
    assert_state_invariants(result)


def test_query_does_not_rerun_agents_or_change_plan_version() -> None:
    calls: list[str] = []
    graph = build_travel_graph(runners=_recording_runners(calls))
    planned = graph.invoke(_full_plan_input())
    plan_version = planned["meta"]["plan_version"]
    domain_versions = {name: planned[name]["version"] for name in ("flight", "hotel", "itinerary")}
    calls.clear()

    result = graph.invoke(_follow_up(planned, "当前酒店是哪一家？", {"intent": "query"}))

    assert calls == []
    assert result["response"]["kind"] == "query"
    assert result["meta"]["plan_version"] == plan_version
    assert {name: result[name]["version"] for name in domain_versions} == domain_versions


def test_hotel_revision_reruns_hotel_and_itinerary_only() -> None:
    calls: list[str] = []
    graph = build_travel_graph(runners=_recording_runners(calls))
    planned = graph.invoke(_full_plan_input())
    versions = {name: planned[name]["version"] for name in ("flight", "hotel", "itinerary")}
    calls.clear()

    result = graph.invoke(
        _follow_up(
            planned,
            "酒店改成五星级",
            {
                "intent": "revise",
                "requirements_patch": {"preferences": {"hotel_preference": "五星级"}},
            },
        )
    )

    assert calls == ["hotel:revise", "itinerary:revise"]
    assert result["flight"]["version"] == versions["flight"]
    assert result["hotel"]["version"] == versions["hotel"] + 1
    assert result["itinerary"]["version"] == versions["itinerary"] + 1
    assert result["requirements"]["preferences"]["hotel_preference"] == "五星级"
    assert_state_invariants(result)


def test_hard_conflict_pauses_before_business_agents() -> None:
    calls: list[str] = []
    graph = build_travel_graph(runners=_recording_runners(calls))
    state = create_initial_state(
        "预算负一元",
        {"intent": "full_plan", "constraints": {"destination_city": "上海", "budget_total": -1}},
    )

    result = graph.invoke(state)

    assert calls == []
    assert result["control"]["status"] == "waiting_user"
    assert result["response"]["kind"] == "clarification"
    assert result["requirements"]["conflicts"][0]["severity"] == "hard"


def test_repeated_critic_revision_degrades_instead_of_looping_forever() -> None:
    critic_calls = 0

    def critic(_state: TravelGraphState) -> ReviewState:
        nonlocal critic_calls
        critic_calls += 1
        return {
            "decision": "revise",
            "violations": [{"type": "hotel_conflict", "target_domain": "hotel"}],
            "revision_tasks": [
                {
                    "task_id": "hotel_fix",
                    "target_domain": "hotel",
                    "reason": "测试重复修订",
                    "allowed_changes": ["hotel", "itinerary"],
                    "forbidden_changes": ["flight"],
                    "status": "pending",
                }
            ],
            "signature": "same_problem",
            "summary": "需要修订",
        }

    calls: list[str] = []
    graph = build_travel_graph(runners=_recording_runners(calls, critic=critic))

    result = graph.invoke(_full_plan_input())

    assert critic_calls == 2
    assert result["control"]["revision_round"] == 1
    assert result["review"]["decision"] == "degrade"
    assert result["response"]["status"] == "best_effort"
    assert calls[-2:] == ["hotel:revise", "itinerary:revise"]


def test_in_memory_checkpointer_restores_state_for_query_turn() -> None:
    saver = InMemorySaver()
    graph = build_travel_graph(checkpointer=saver)
    config = {"configurable": {"thread_id": "goal-checkpoint-test"}}

    planned = graph.invoke(_full_plan_input(), config)
    plan_version = planned["meta"]["plan_version"]
    result = graph.invoke(create_turn_update("现在的方案是什么？", {"intent": "query"}), config)
    history = list(graph.get_state_history(config))

    assert result["response"]["kind"] == "query"
    assert result["meta"]["plan_version"] == plan_version
    assert len(history) >= 4
    assert graph.get_state(config).values["plan"]["status"] == "ready"
