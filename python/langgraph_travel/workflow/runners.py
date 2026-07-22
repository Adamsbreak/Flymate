from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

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
