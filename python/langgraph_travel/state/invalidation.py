from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable

from .contracts import DomainState, TravelGraphState


DOMAIN_ORDER = ("flight", "hotel", "itinerary")

FIELD_DEPENDENCIES: dict[str, set[str]] = {
    "departure_city": {"flight"},
    "destination_city": {"flight", "hotel", "itinerary"},
    "start_date": {"flight", "hotel", "itinerary"},
    "end_date": {"flight", "hotel", "itinerary"},
    "days": {"itinerary"},
    "people_count": {"flight", "hotel", "itinerary"},
    "budget_total": {"hotel", "itinerary"},
    "flight": {"flight", "itinerary"},
    "flight_preference": {"flight", "itinerary"},
    "hotel": {"hotel", "itinerary"},
    "hotel_preference": {"hotel", "itinerary"},
    "hotel_requirement": {"hotel", "itinerary"},
    "interests": {"itinerary"},
    "pace": {"itinerary"},
    "itinerary": {"itinerary"},
    "itinerary_requirement": {"itinerary"},
}


def infer_affected_domains(patch: dict[str, Any]) -> list[str]:
    affected: set[str] = set()
    for section, values in patch.items():
        if section in {"constraints", "preferences"} and isinstance(values, dict):
            fields = values.keys()
        else:
            fields = (section,)
        for field in fields:
            affected.update(FIELD_DEPENDENCIES.get(str(field), set()))
    return expand_affected_domains(affected)


def expand_affected_domains(domains: Iterable[str]) -> list[str]:
    """Apply cross-domain dependencies while preserving execution order."""

    affected = set(domains)
    if "flight" in affected or "hotel" in affected:
        affected.add("itinerary")
    return [domain for domain in DOMAIN_ORDER if domain in affected]


def stale_domain(domain: DomainState) -> DomainState:
    result = deepcopy(domain)
    if result["status"] != "empty":
        result["status"] = "stale"
    else:
        result["status"] = "pending"
    return result


def invalidate_domains(state: TravelGraphState, domains: Iterable[str]) -> dict[str, Any]:
    selected = set(domains)
    update: dict[str, Any] = {}
    for domain in DOMAIN_ORDER:
        if domain in selected:
            update[domain] = stale_domain(state[domain])
    if selected:
        plan = deepcopy(state["plan"])
        if plan["status"] != "empty":
            plan["status"] = "stale"
        update["plan"] = plan
    return update
