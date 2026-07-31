from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from .contracts import DomainState, RequestState, TravelGraphState


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def empty_domain_state() -> DomainState:
    return {
        "status": "empty",
        "version": 0,
        "input_fingerprint": None,
        "dependency_versions": {},
        "candidate_refs": [],
        "selected_id": None,
        "data": {},
        "assumptions": [],
        "issues": [],
        "summary": "",
    }


def empty_request(message: str = "", structured: dict[str, Any] | None = None) -> RequestState:
    return {
        "raw_input": message,
        "structured": deepcopy(structured or {}),
        "intent": "full_plan",
        "target_domains": [],
        "change_patch": {},
        "confidence": 0.0,
    }


def create_initial_state(
    message: str = "",
    structured: dict[str, Any] | None = None,
    *,
    user_id: str = "user_001",
    goal_id: str | None = None,
    turn_id: str | None = None,
    max_revision_rounds: int = 2,
) -> TravelGraphState:
    now = utc_now()
    return {
        "meta": {
            "user_id": user_id,
            "goal_id": goal_id or f"goal_{uuid4().hex[:12]}",
            "turn_id": turn_id or f"turn_{uuid4().hex[:12]}",
            "state_version": 0,
            "plan_version": 0,
            "created_at": now,
            "updated_at": now,
        },
        "conversation": {
            "recent_messages": ([{"role": "user", "content": message}] if message else []),
            "history_summary": "",
            "pending_question": None,
        },
        "request": empty_request(message, structured),
        "requirements": {
            "constraints": {},
            "preferences": {},
            "effective_preferences": {},
            "preference_provenance": {},
            "assumptions": [],
            "conflicts": [],
            "preference_snapshot_version": None,
        },
        "preference_memory": {
            "load_status": "not_loaded",
            "profile_version": None,
            "active_preferences": [],
            "matched_preferences": [],
            "evidence_to_record": [],
            "source": "none",
            "error": None,
        },
        "control": {
            "strategy": None,
            "phase": "created",
            "affected_domains": [],
            "completed_domains": [],
            "execution_plan": None,
            "revision_round": 0,
            "max_revision_rounds": max_revision_rounds,
            "last_revision_signature": None,
            "route_decision": None,
            "status": "idle",
        },
        "flight": empty_domain_state(),
        "hotel": empty_domain_state(),
        "itinerary": empty_domain_state(),
        "plan": {
            "status": "empty",
            "version": 0,
            "candidates": [],
            "selected": {},
            "summary": "",
        },
        "review": {
            "decision": "pending",
            "violations": [],
            "revision_tasks": [],
            "signature": None,
            "summary": "",
        },
        "response": None,
        "events": [],
    }


def create_turn_update(message: str, structured: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a partial input for a checkpointer-backed follow-up turn."""

    return {
        "request": empty_request(message, structured),
        "response": None,
    }
