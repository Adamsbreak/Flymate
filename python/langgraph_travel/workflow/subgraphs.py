from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

from langgraph.graph import END, START, StateGraph

from langgraph_travel.state.contracts import TravelGraphState
from langgraph_travel.state.invalidation import expand_affected_domains, invalidate_domains

from .runners import AgentRunners


def _domain_node(domain: str, phase: str, runners: AgentRunners):
    runner = getattr(runners, domain)

    def run(state: TravelGraphState) -> dict[str, Any]:
        return {domain: runner(state, phase)}

    run.__name__ = f"{domain}_{phase}"
    return run


def build_poi_first_subgraph(runners: AgentRunners):
    builder = StateGraph(TravelGraphState)
    builder.add_node("itinerary_draft", _domain_node("itinerary", "draft", runners))
    builder.add_node("hotel", _domain_node("hotel", "search", runners))
    builder.add_node("flight", _domain_node("flight", "search", runners))
    builder.add_node("itinerary_finalize", _domain_node("itinerary", "finalize", runners))
    builder.add_edge(START, "itinerary_draft")
    builder.add_edge("itinerary_draft", "hotel")
    builder.add_edge("hotel", "flight")
    builder.add_edge("flight", "itinerary_finalize")
    builder.add_edge("itinerary_finalize", END)
    return builder.compile()


def build_flight_first_subgraph(runners: AgentRunners):
    builder = StateGraph(TravelGraphState)
    builder.add_node("flight", _domain_node("flight", "search", runners))
    builder.add_node("itinerary_draft", _domain_node("itinerary", "draft", runners))
    builder.add_node("hotel", _domain_node("hotel", "search", runners))
    builder.add_node("itinerary_finalize", _domain_node("itinerary", "finalize", runners))
    builder.add_edge(START, "flight")
    builder.add_edge("flight", "itinerary_draft")
    builder.add_edge("itinerary_draft", "hotel")
    builder.add_edge("hotel", "itinerary_finalize")
    builder.add_edge("itinerary_finalize", END)
    return builder.compile()


def build_targeted_revision_subgraph(runners: AgentRunners):
    builder = StateGraph(TravelGraphState)

    def revise_flight(state: TravelGraphState) -> dict[str, Any]:
        if "flight" not in state["control"]["affected_domains"]:
            return {}
        return {"flight": runners.flight(state, "revise")}

    def revise_hotel(state: TravelGraphState) -> dict[str, Any]:
        if "hotel" not in state["control"]["affected_domains"]:
            return {}
        return {"hotel": runners.hotel(state, "revise")}

    def revise_itinerary(state: TravelGraphState) -> dict[str, Any]:
        if "itinerary" not in state["control"]["affected_domains"]:
            return {}
        return {"itinerary": runners.itinerary(state, "revise")}

    builder.add_node("revise_flight", revise_flight)
    builder.add_node("revise_hotel", revise_hotel)
    builder.add_node("revise_itinerary", revise_itinerary)
    builder.add_edge(START, "revise_flight")
    builder.add_edge("revise_flight", "revise_hotel")
    builder.add_edge("revise_hotel", "revise_itinerary")
    builder.add_edge("revise_itinerary", END)
    return builder.compile()


def _review_signature(review: dict[str, Any]) -> str:
    value = {
        "violations": review.get("violations") or [],
        "targets": [task.get("target_domain") for task in review.get("revision_tasks") or []],
    }
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_critic_subgraph(runners: AgentRunners):
    builder = StateGraph(TravelGraphState)

    def evaluate(state: TravelGraphState) -> dict[str, Any]:
        return {"review": runners.critic(state)}

    def revision_router(state: TravelGraphState) -> dict[str, Any]:
        review = deepcopy(state["review"])
        control = deepcopy(state["control"])
        decision = review["decision"]

        if decision == "revise":
            signature = review.get("signature") or _review_signature(review)
            targets = [task["target_domain"] for task in review["revision_tasks"] if task["status"] == "pending"]
            targets = expand_affected_domains(targets)
            if (
                not targets
                or control["revision_round"] >= control["max_revision_rounds"]
                or signature == control.get("last_revision_signature")
            ):
                review["decision"] = "degrade"
                review["summary"] = "修订已无可执行目标、达到上限或重复出现相同问题，返回当前最佳结果"
                control["route_decision"] = "finish"
            else:
                control["revision_round"] += 1
                control["last_revision_signature"] = signature
                control["affected_domains"] = targets
                control["route_decision"] = "revise"
                control["phase"] = "revision_requested"
        elif decision == "clarify":
            control["route_decision"] = "clarify"
            control["status"] = "waiting_user"
        else:
            control["route_decision"] = "finish"

        update: dict[str, Any] = {"review": review, "control": control}
        if review["decision"] == "revise":
            update.update(invalidate_domains(state, control["affected_domains"]))
        return update

    builder.add_node("evaluate", evaluate)
    builder.add_node("revision_router", revision_router)
    builder.add_edge(START, "evaluate")
    builder.add_edge("evaluate", "revision_router")
    builder.add_edge("revision_router", END)
    return builder.compile()
