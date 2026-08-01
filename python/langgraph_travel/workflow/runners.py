from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from langgraph_travel.agents.flight_agent import FlightAgent
from langgraph_travel.agents.hotel_agent import HotelAgent
from langgraph_travel.agents.itinerary_agent import ItineraryAgent
from langgraph_travel.state.context_compiler import ContextCompiler
from langgraph_travel.state.contracts import DomainState, ReviewState, TravelGraphState


DomainRunner = Callable[[TravelGraphState, str], DomainState]
CriticRunner = Callable[[TravelGraphState], ReviewState]


@dataclass(frozen=True)
class AgentRunners:
    flight: DomainRunner
    hotel: DomainRunner
    itinerary: DomainRunner
    critic: CriticRunner


def _fingerprint(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _domain_runner(domain: str) -> DomainRunner:
    def run(state: TravelGraphState, phase: str) -> DomainState:
        previous = state[domain]
        version = previous["version"] + 1
        requirements = state["requirements"]
        dependency_versions = {
            "flight": state["flight"]["version"],
            "hotel": state["hotel"]["version"],
            "itinerary": state["itinerary"]["version"],
        }
        data = deepcopy(previous["data"])
        phases = list(data.get("phases") or [])
        phases.append(phase)
        data.update(
            {
                "domain": domain,
                "phase": phase,
                "phases": phases,
                "placeholder": True,
                "requirements": deepcopy(requirements),
            }
        )
        return {
            "status": "ready",
            "version": version,
            "input_fingerprint": _fingerprint(
                {
                    "domain": domain,
                    "phase": phase,
                    "requirements": requirements,
                    "dependencies": dependency_versions,
                }
            ),
            "dependency_versions": dependency_versions,
            "candidate_refs": [f"{domain}:placeholder:{version}"],
            "selected_id": f"{domain}_placeholder_{version}",
            "data": data,
            "assumptions": list(previous["assumptions"]),
            "issues": [],
            "summary": f"{domain} {phase} framework result",
        }

    run.__name__ = f"default_{domain}_runner"
    return run


def default_critic(state: TravelGraphState) -> ReviewState:
    hard_conflicts = [
        conflict for conflict in state["requirements"]["conflicts"] if conflict["severity"] == "hard" and conflict["status"] == "open"
    ]
    if hard_conflicts:
        return {
            "decision": "clarify",
            "violations": [dict(conflict) for conflict in hard_conflicts],
            "revision_tasks": [],
            "signature": _fingerprint(hard_conflicts),
            "summary": "存在必须由用户处理的硬冲突",
        }

    missing = [domain for domain in ("flight", "hotel", "itinerary") if state[domain]["status"] != "ready"]
    if missing:
        tasks = [
            {
                "task_id": f"revise_{domain}",
                "target_domain": domain,
                "reason": f"{domain} 尚未就绪",
                "allowed_changes": [domain],
                "forbidden_changes": [item for item in ("flight", "hotel", "itinerary") if item != domain],
                "status": "pending",
            }
            for domain in missing
        ]
        return {
            "decision": "revise",
            "violations": [{"type": "missing_domain", "target_domain": item} for item in missing],
            "revision_tasks": tasks,
            "signature": _fingerprint(missing),
            "summary": "部分业务结果尚未就绪",
        }

    return {
        "decision": "accept",
        "violations": [],
        "revision_tasks": [],
        "signature": None,
        "summary": "框架级一致性检查通过",
    }


def default_runners() -> AgentRunners:
    return AgentRunners(
        flight=_domain_runner("flight"),
        hotel=_domain_runner("hotel"),
        itinerary=_domain_runner("itinerary"),
        critic=default_critic,
    )


def domestic_runners(
    *,
    flight_agent: FlightAgent | None = None,
    hotel_agent: HotelAgent | None = None,
    itinerary_agent: ItineraryAgent | None = None,
    context_compiler: ContextCompiler | None = None,
) -> AgentRunners:
    """Run the existing domestic provider agents from the native workflow.

    This is the production bridge: business agents receive only constraints,
    effective preferences, and their declared upstream summaries.
    """

    agents = {
        "flight": flight_agent or FlightAgent(),
        "hotel": hotel_agent or HotelAgent(),
        "itinerary": itinerary_agent or ItineraryAgent(),
    }
    compiler = context_compiler or ContextCompiler()

    def make_runner(domain: str) -> DomainRunner:
        def run(state: TravelGraphState, phase: str) -> DomainState:
            previous = state[domain]
            dependencies = {
                "flight": state["flight"]["version"],
                "hotel": state["hotel"]["version"],
                "itinerary": state["itinerary"]["version"],
            }
            context: dict[str, Any] = {}
            try:
                revision_task = _revision_task(state, domain)
                if domain == "hotel":
                    context = compiler.for_hotel(
                        state,
                        phase=phase,
                        task=revision_task,
                    ).to_agent_input()
                elif domain == "flight":
                    context = compiler.for_flight(
                        state,
                        phase=phase,
                        task=revision_task,
                    ).to_agent_input()
                elif domain == "itinerary":
                    context = compiler.for_itinerary(
                        state,
                        phase=phase,
                        task=revision_task,
                    ).to_agent_input()
                else:
                    context = {
                        "constraints": deepcopy(state["requirements"]["constraints"]),
                        "preferences": deepcopy(
                            state["requirements"]["effective_preferences"]
                        ),
                        "flight_summary": deepcopy(state["flight"]["data"]),
                        "hotel_summary": deepcopy(state["hotel"]["data"]),
                        "itinerary_summary": deepcopy(state["itinerary"]["data"]),
                        "task": revision_task,
                        "phase": phase,
                    }
                output = agents[domain].run(context)
            except Exception as exc:
                return {
                    "status": "failed",
                    "version": previous["version"] + 1,
                    "input_fingerprint": _fingerprint(
                        {"domain": domain, "phase": phase, "context": context}
                    ),
                    "dependency_versions": dependencies,
                    "candidate_refs": [],
                    "selected_id": None,
                    "data": deepcopy(previous["data"]),
                    "assumptions": list(previous["assumptions"]),
                    "issues": [
                        {
                            "type": "provider_exception",
                            "domain": domain,
                            "message": f"{type(exc).__name__}: {exc}",
                        }
                    ],
                    "summary": f"{domain} provider failed; preserved best available state",
                }

            patch: dict[str, Any] = {}
            if output.proposals:
                patch = deepcopy(output.proposals[0].patch)
            candidate_refs = _candidate_refs(domain, patch)
            selected_id = (
                patch.get("selected_candidate_id")
                or patch.get("selected_hotel_id")
                or (candidate_refs[0] if candidate_refs else None)
            )
            return {
                "status": "ready"
                if output.status in {"success", "fallback"}
                else "failed",
                "version": previous["version"] + 1,
                "input_fingerprint": _fingerprint(
                    {
                        "domain": domain,
                        "phase": phase,
                        "context": context,
                        "dependencies": dependencies,
                    }
                ),
                "dependency_versions": dependencies,
                "candidate_refs": candidate_refs,
                "selected_id": str(selected_id) if selected_id else None,
                "data": patch,
                "assumptions": list(previous["assumptions"]),
                "issues": [item.model_dump(mode="json") for item in output.issues],
                "summary": output.summary,
            }

        run.__name__ = f"domestic_{domain}_runner"
        return run

    return AgentRunners(
        flight=make_runner("flight"),
        hotel=make_runner("hotel"),
        itinerary=make_runner("itinerary"),
        critic=default_critic,
    )


def _revision_task(state: TravelGraphState, domain: str) -> dict[str, Any]:
    task = next(
        (
            item
            for item in state["review"]["revision_tasks"]
            if item["target_domain"] == domain and item["status"] == "pending"
        ),
        None,
    )
    if task is None:
        return {}
    return {
        "goal": task["reason"],
        "constraints": task["allowed_changes"],
        "allowed_changes": task["allowed_changes"],
        "forbidden_changes": task["forbidden_changes"],
    }


def _candidate_refs(domain: str, patch: dict[str, Any]) -> list[str]:
    candidates = patch.get("candidates") or patch.get("daily_plan") or []
    result: list[str] = []
    for index, item in enumerate(candidates[:20]):
        if not isinstance(item, dict):
            result.append(f"{domain}:{index}")
            continue
        candidate_id = (
            item.get("candidate_id")
            or item.get("hotel_id")
            or item.get("date")
            or f"{domain}:{index}"
        )
        result.append(str(candidate_id))
    return result
