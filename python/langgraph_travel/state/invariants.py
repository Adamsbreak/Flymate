from __future__ import annotations

import json
from typing import Any

from .contracts import TravelGraphState


VALID_DOMAIN_STATUSES = {"empty", "pending", "running", "ready", "stale", "failed"}


def assert_state_invariants(state: TravelGraphState) -> None:
    for domain_name in ("flight", "hotel", "itinerary"):
        domain = state[domain_name]
        if domain["status"] not in VALID_DOMAIN_STATUSES:
            raise ValueError(f"invalid {domain_name} status: {domain['status']}")
        if domain["version"] < 0:
            raise ValueError(f"invalid {domain_name} version")

    control = state["control"]
    if control["revision_round"] > control["max_revision_rounds"]:
        raise ValueError("revision round exceeded configured maximum")
    if state["plan"]["version"] != state["meta"]["plan_version"]:
        raise ValueError("plan version and meta plan version diverged")

    json.dumps(state, ensure_ascii=False)


def is_json_serializable(value: Any) -> bool:
    try:
        json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return False
    return True
