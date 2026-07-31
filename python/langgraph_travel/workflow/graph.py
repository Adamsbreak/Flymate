from __future__ import annotations

from copy import deepcopy
from typing import Any
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from langgraph_travel.preferences import (
    PreferenceEvidence,
    PreferenceService,
    TurnInterpreter,
)
from langgraph_travel.state.contracts import TravelGraphState
from langgraph_travel.state.factory import utc_now
from langgraph_travel.state.invalidation import DOMAIN_ORDER, invalidate_domains

from .orchestration import build_orchestration_subgraph
from .runners import AgentRunners, default_runners
from .subgraphs import (
    build_critic_subgraph,
    build_flight_first_subgraph,
    build_poi_first_subgraph,
    build_targeted_revision_subgraph,
)


def prepare_execution(state: TravelGraphState) -> dict[str, Any]:
    control = deepcopy(state["control"])
    request = state["request"]
    meta = deepcopy(state["meta"])
    meta["state_version"] += 1
    meta["updated_at"] = utc_now()
    update: dict[str, Any] = {"control": control, "meta": meta}

    if request["intent"] == "full_plan":
        control["affected_domains"] = list(DOMAIN_ORDER)
        control["revision_round"] = 0
        control["last_revision_signature"] = None
        update.update(invalidate_domains(state, DOMAIN_ORDER))
        update["review"] = {
            "decision": "pending",
            "violations": [],
            "revision_tasks": [],
            "signature": None,
            "summary": "",
        }
    elif request["intent"] == "revise":
        update.update(invalidate_domains(state, control["affected_domains"]))
    elif request["intent"] == "clarify":
        control["status"] = "waiting_user"

    return update


def assemble_plan(state: TravelGraphState) -> dict[str, Any]:
    domain_states = {domain: state[domain] for domain in DOMAIN_ORDER}
    ready = all(value["status"] == "ready" for value in domain_states.values())
    version = state["plan"]["version"] + 1
    selected = {domain: deepcopy(value["data"]) for domain, value in domain_states.items()}
    plan = {
        "status": "ready" if ready else "failed",
        "version": version,
        "candidates": [],
        "selected": selected,
        "summary": "旅行方案框架已完成组装" if ready else "旅行方案仍有未就绪部分",
    }
    meta = deepcopy(state["meta"])
    meta["plan_version"] = version
    meta["state_version"] += 1
    meta["updated_at"] = utc_now()
    return {"plan": plan, "meta": meta}


def answer_query(state: TravelGraphState) -> dict[str, Any]:
    summary = state["plan"]["summary"] or "当前还没有可查询的旅行方案"
    return {
        "response": {
            "kind": "query",
            "status": "completed",
            "content": summary,
            "data": {"plan": deepcopy(state["plan"]["selected"])},
        },
        "control": {**state["control"], "phase": "query_answered", "status": "completed"},
    }


def ask_for_clarification(state: TravelGraphState) -> dict[str, Any]:
    conflicts = state["requirements"]["conflicts"]
    prompt = conflicts[0]["message"] if conflicts else "需要补充信息后才能继续规划"
    conversation = deepcopy(state["conversation"])
    conversation["pending_question"] = {
        "question_id": f"question_{uuid4().hex[:10]}",
        "prompt": prompt,
        "options": conflicts[0].get("alternatives", []) if conflicts else [],
        "reason": "hard_constraint_conflict" if conflicts else "missing_information",
    }
    control = deepcopy(state["control"])
    control.update({"phase": "waiting_user", "status": "waiting_user"})
    return {
        "conversation": conversation,
        "control": control,
        "response": {
            "kind": "clarification",
            "status": "waiting_user",
            "content": prompt,
            "data": {"conflicts": deepcopy(conflicts)},
        },
    }


def build_final_response(state: TravelGraphState) -> dict[str, Any]:
    decision = state["review"]["decision"]
    status = "best_effort" if decision == "degrade" else "completed"
    control = deepcopy(state["control"])
    control.update({"phase": "finished", "status": "completed", "route_decision": "finish"})
    return {
        "control": control,
        "response": {
            "kind": "plan",
            "status": status,
            "content": state["plan"]["summary"],
            "data": {
                "plan": deepcopy(state["plan"]["selected"]),
                "review": deepcopy(state["review"]),
                "strategy": state["control"]["strategy"],
            },
        },
    }


def record_preference_evidence(
    state: TravelGraphState,
    service: PreferenceService | None,
) -> dict[str, Any]:
    if service is None:
        return {}
    recorded: list[dict[str, Any]] = []
    for index, item in enumerate(state["preference_memory"]["evidence_to_record"]):
        try:
            payload = {
                **item,
                "event_id": item.get("event_id")
                or f"{state['meta']['turn_id']}:preference:{index}",
                "user_id": state["meta"]["user_id"],
                "goal_id": item.get("goal_id") or state["meta"]["goal_id"],
                "turn_id": item.get("turn_id") or state["meta"]["turn_id"],
            }
            evidence = PreferenceEvidence.model_validate(payload)
            version = service.record(evidence)
            recorded.append(
                {
                    "event_id": evidence.event_id,
                    "type": "preference_evidence_recorded",
                    "source": "preference_memory",
                    "payload": {"profile_version": version},
                }
            )
        except Exception as exc:
            recorded.append(
                {
                    "event_id": f"{state['meta']['turn_id']}:preference_error:{index}",
                    "type": "preference_evidence_failed",
                    "source": "preference_memory",
                    "payload": {"error": f"{type(exc).__name__}: {exc}"},
                }
            )
    return {"events": recorded} if recorded else {}


def _route_after_orchestration(state: TravelGraphState) -> str:
    route = state["control"].get("route_decision")
    if route in {"query", "clarify", "revise", "poi_first", "flight_first"}:
        return str(route)
    return "clarify"


def _route_after_critic(state: TravelGraphState) -> str:
    decision = state["review"]["decision"]
    if decision == "revise":
        return "revise"
    if decision == "clarify":
        return "clarify"
    return "finish"


def build_travel_graph(
    *,
    runners: AgentRunners | None = None,
    checkpointer: Any = None,
    preference_service: PreferenceService | None = None,
    turn_interpreter: TurnInterpreter | None = None,
):
    active_runners = runners or default_runners()
    builder = StateGraph(TravelGraphState)
    builder.add_node(
        "orchestration",
        build_orchestration_subgraph(
            preference_service=preference_service,
            turn_interpreter=turn_interpreter,
        ),
    )
    builder.add_node("prepare_execution", prepare_execution)
    builder.add_node("query_answer", answer_query)
    builder.add_node("clarification", ask_for_clarification)
    builder.add_node("poi_first", build_poi_first_subgraph(active_runners))
    builder.add_node("flight_first", build_flight_first_subgraph(active_runners))
    builder.add_node("targeted_revision", build_targeted_revision_subgraph(active_runners))
    builder.add_node("assemble_plan", assemble_plan)
    builder.add_node("critic", build_critic_subgraph(active_runners))
    builder.add_node("final_response", build_final_response)
    builder.add_node(
        "record_preference_evidence",
        lambda state: record_preference_evidence(state, preference_service),
    )

    builder.add_edge(START, "orchestration")
    builder.add_edge("orchestration", "prepare_execution")
    builder.add_conditional_edges(
        "prepare_execution",
        _route_after_orchestration,
        {
            "query": "query_answer",
            "clarify": "clarification",
            "revise": "targeted_revision",
            "poi_first": "poi_first",
            "flight_first": "flight_first",
        },
    )
    builder.add_edge("query_answer", "record_preference_evidence")
    builder.add_edge("clarification", "record_preference_evidence")
    builder.add_edge("poi_first", "assemble_plan")
    builder.add_edge("flight_first", "assemble_plan")
    builder.add_edge("targeted_revision", "assemble_plan")
    builder.add_edge("assemble_plan", "critic")
    builder.add_conditional_edges(
        "critic",
        _route_after_critic,
        {"revise": "targeted_revision", "clarify": "clarification", "finish": "final_response"},
    )
    builder.add_edge("final_response", "record_preference_evidence")
    builder.add_edge("record_preference_evidence", END)
    return builder.compile(checkpointer=checkpointer)
