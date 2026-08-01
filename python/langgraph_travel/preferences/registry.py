from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal


MergeStrategy = Literal["replace", "append_unique", "setdefault"]
ValueKind = Literal["string", "string_list", "boolean"]


@dataclass(frozen=True)
class InjectionTarget:
    path: tuple[str, ...]
    merge_strategy: MergeStrategy = "replace"
    constant_value: Any = None
    use_constant: bool = False


@dataclass(frozen=True)
class PreferenceDefinition:
    key: str
    domain: str
    value_kind: ValueKind
    consumers: tuple[str, ...]
    injection_targets: tuple[InjectionTarget, ...]
    multi_value: bool = False
    allowed_values: tuple[str, ...] = ()
    description: str = ""


HOTEL_PREFERENCE_REGISTRY: dict[str, PreferenceDefinition] = {
    "hotel.brand": PreferenceDefinition(
        key="hotel.brand",
        domain="hotel",
        value_kind="string_list",
        consumers=("hotel", "critic"),
        multi_value=True,
        description="Preferred hotel brands.",
        injection_targets=(
            InjectionTarget(
                ("hotel_requirement", "api_search", "keywords"),
                "append_unique",
            ),
            InjectionTarget(
                ("hotel_requirement", "filters", "brand_aliases"),
                "append_unique",
            ),
            InjectionTarget(
                ("hotel_requirement", "filters", "require_brand_match"),
                "setdefault",
                constant_value=False,
                use_constant=True,
            ),
        ),
    ),
    "hotel.area": PreferenceDefinition(
        key="hotel.area",
        domain="hotel",
        value_kind="string",
        consumers=("hotel", "critic"),
        description="Preferred accommodation area or landmark.",
        injection_targets=(InjectionTarget(("hotel_preference",)),),
    ),
    "hotel.star_rating": PreferenceDefinition(
        key="hotel.star_rating",
        domain="hotel",
        value_kind="string",
        consumers=("hotel", "critic"),
        description="Preferred hotel star category.",
        injection_targets=(
            InjectionTarget(("hotel_requirement", "api_search", "hotel_stars")),
        ),
    ),
    "hotel.type": PreferenceDefinition(
        key="hotel.type",
        domain="hotel",
        value_kind="string",
        consumers=("hotel", "critic"),
        description="Preferred hotel type.",
        injection_targets=(
            InjectionTarget(("hotel_requirement", "api_search", "hotel_types")),
        ),
    ),
    "hotel.bed_type": PreferenceDefinition(
        key="hotel.bed_type",
        domain="hotel",
        value_kind="string_list",
        consumers=("hotel", "critic"),
        multi_value=True,
        description="Preferred room bed types.",
        injection_targets=(
            InjectionTarget(
                ("hotel_requirement", "api_search", "bed_types"),
                "append_unique",
            ),
        ),
    ),
    "hotel.amenities": PreferenceDefinition(
        key="hotel.amenities",
        domain="hotel",
        value_kind="string_list",
        consumers=("hotel", "critic"),
        multi_value=True,
        description="Preferred hotel amenities.",
        injection_targets=(
            InjectionTarget(
                ("hotel_requirement", "filters", "required_amenities"),
                "append_unique",
            ),
        ),
    ),
    "hotel.quiet": PreferenceDefinition(
        key="hotel.quiet",
        domain="hotel",
        value_kind="boolean",
        consumers=("hotel", "critic"),
        description="Prefer a quiet hotel.",
        injection_targets=(
            InjectionTarget(("hotel_requirement", "ranking", "prefer_quiet")),
        ),
    ),
    "hotel.safe_at_night": PreferenceDefinition(
        key="hotel.safe_at_night",
        domain="hotel",
        value_kind="boolean",
        consumers=("hotel", "critic"),
        description="Prefer an area that feels safe at night.",
        injection_targets=(
            InjectionTarget(
                ("hotel_requirement", "ranking", "prefer_safe_at_night")
            ),
        ),
    ),
    "hotel.subway_access": PreferenceDefinition(
        key="hotel.subway_access",
        domain="hotel",
        value_kind="boolean",
        consumers=("hotel", "critic"),
        description="Prefer convenient subway access.",
        injection_targets=(
            InjectionTarget(
                ("hotel_requirement", "ranking", "prefer_subway_access")
            ),
        ),
    ),
    "hotel.new_hotel": PreferenceDefinition(
        key="hotel.new_hotel",
        domain="hotel",
        value_kind="boolean",
        consumers=("hotel", "critic"),
        description="Prefer newer hotels.",
        injection_targets=(
            InjectionTarget(("hotel_requirement", "ranking", "prefer_new_hotel")),
        ),
    ),
    "hotel.avoid_remote_area": PreferenceDefinition(
        key="hotel.avoid_remote_area",
        domain="hotel",
        value_kind="boolean",
        consumers=("hotel", "critic"),
        description="Avoid remote accommodation areas.",
        injection_targets=(
            InjectionTarget(("hotel_requirement", "ranking", "avoid_remote_area")),
        ),
    ),
    "hotel.review_keywords": PreferenceDefinition(
        key="hotel.review_keywords",
        domain="hotel",
        value_kind="string_list",
        consumers=("hotel", "critic"),
        multi_value=True,
        description="Positive review attributes the user values.",
        injection_targets=(
            InjectionTarget(
                ("hotel_requirement", "ranking", "review_keywords"),
                "append_unique",
            ),
        ),
    ),
    "hotel.negative_review_avoid": PreferenceDefinition(
        key="hotel.negative_review_avoid",
        domain="hotel",
        value_kind="string_list",
        consumers=("hotel", "critic"),
        multi_value=True,
        description="Negative review attributes the user wants to avoid.",
        injection_targets=(
            InjectionTarget(
                ("hotel_requirement", "ranking", "negative_review_avoid"),
                "append_unique",
            ),
        ),
    ),
}


FLIGHT_PREFERENCE_REGISTRY: dict[str, PreferenceDefinition] = {
    "flight.airline": PreferenceDefinition(
        key="flight.airline",
        domain="flight",
        value_kind="string_list",
        consumers=("flight", "critic"),
        multi_value=True,
        description="Preferred airlines.",
        injection_targets=(
            InjectionTarget(
                ("flight_requirement", "ranking", "preferred_airlines"),
                "append_unique",
            ),
        ),
    ),
    "flight.cabin_class": PreferenceDefinition(
        key="flight.cabin_class",
        domain="flight",
        value_kind="string",
        consumers=("flight", "critic"),
        allowed_values=("economy", "premium_economy", "business", "first"),
        description="Preferred cabin class using a canonical API value.",
        injection_targets=(
            InjectionTarget(("flight_requirement", "api_search", "cabin_class")),
        ),
    ),
    "flight.departure_time_window": PreferenceDefinition(
        key="flight.departure_time_window",
        domain="flight",
        value_kind="string",
        consumers=("flight", "critic"),
        allowed_values=("morning", "afternoon", "evening", "night"),
        description="Preferred outbound departure time window.",
        injection_targets=(
            InjectionTarget(
                ("flight_requirement", "ranking", "departure_time_window")
            ),
        ),
    ),
    "flight.return_time_window": PreferenceDefinition(
        key="flight.return_time_window",
        domain="flight",
        value_kind="string",
        consumers=("flight", "critic"),
        allowed_values=("morning", "afternoon", "evening", "night"),
        description="Preferred return departure time window.",
        injection_targets=(
            InjectionTarget(("flight_requirement", "ranking", "return_time_window")),
        ),
    ),
    "flight.avoid_red_eye": PreferenceDefinition(
        key="flight.avoid_red_eye",
        domain="flight",
        value_kind="boolean",
        consumers=("flight", "critic"),
        description="Avoid flights departing late at night or before dawn.",
        injection_targets=(
            InjectionTarget(("flight_requirement", "ranking", "avoid_red_eye")),
        ),
    ),
    "flight.prefer_direct": PreferenceDefinition(
        key="flight.prefer_direct",
        domain="flight",
        value_kind="boolean",
        consumers=("flight", "critic"),
        description="Prefer nonstop flights without making them mandatory.",
        injection_targets=(
            InjectionTarget(("flight_requirement", "ranking", "prefer_direct")),
        ),
    ),
}


ITINERARY_PREFERENCE_REGISTRY: dict[str, PreferenceDefinition] = {
    "itinerary.interests": PreferenceDefinition(
        key="itinerary.interests",
        domain="itinerary",
        value_kind="string_list",
        consumers=("itinerary", "critic"),
        multi_value=True,
        description="Durable attraction themes and activity interests.",
        injection_targets=(
            InjectionTarget(("interests",), "append_unique"),
            InjectionTarget(
                ("itinerary_requirement", "themes"),
                "append_unique",
            ),
        ),
    ),
    "itinerary.pace": PreferenceDefinition(
        key="itinerary.pace",
        domain="itinerary",
        value_kind="string",
        consumers=("itinerary", "critic"),
        allowed_values=("slow", "normal", "packed"),
        description="Preferred daily activity density.",
        injection_targets=(
            InjectionTarget(("pace",)),
            InjectionTarget(("itinerary_requirement", "pace")),
        ),
    ),
    "itinerary.avoid": PreferenceDefinition(
        key="itinerary.avoid",
        domain="itinerary",
        value_kind="string_list",
        consumers=("itinerary", "critic"),
        multi_value=True,
        description="Activity or place attributes the user usually avoids.",
        injection_targets=(
            InjectionTarget(("avoid",), "append_unique"),
            InjectionTarget(
                ("itinerary_requirement", "avoid"),
                "append_unique",
            ),
        ),
    ),
    "itinerary.environment": PreferenceDefinition(
        key="itinerary.environment",
        domain="itinerary",
        value_kind="string",
        consumers=("itinerary", "critic"),
        allowed_values=("indoor", "outdoor", "mixed"),
        description="Preferred indoor/outdoor activity environment.",
        injection_targets=(
            InjectionTarget(("itinerary_requirement", "environment")),
        ),
    ),
    "itinerary.mobility_mode": PreferenceDefinition(
        key="itinerary.mobility_mode",
        domain="itinerary",
        value_kind="string",
        consumers=("itinerary", "critic"),
        allowed_values=("walking", "transit", "taxi", "mixed"),
        description="Preferred local travel mode.",
        injection_targets=(
            InjectionTarget(("itinerary_requirement", "mobility_mode")),
        ),
    ),
    "itinerary.walking_tolerance": PreferenceDefinition(
        key="itinerary.walking_tolerance",
        domain="itinerary",
        value_kind="string",
        consumers=("itinerary", "critic"),
        allowed_values=("low", "medium", "high"),
        description="Usual tolerance for walking-intensive itineraries.",
        injection_targets=(
            InjectionTarget(("itinerary_requirement", "walking_tolerance")),
        ),
    ),
    "itinerary.compact_route": PreferenceDefinition(
        key="itinerary.compact_route",
        domain="itinerary",
        value_kind="boolean",
        consumers=("itinerary", "critic"),
        description="Prefer geographically compact daily routes.",
        injection_targets=(InjectionTarget(("compact_route",)),),
    ),
}


PREFERENCE_REGISTRY: dict[str, PreferenceDefinition] = {
    **HOTEL_PREFERENCE_REGISTRY,
    **FLIGHT_PREFERENCE_REGISTRY,
    **ITINERARY_PREFERENCE_REGISTRY,
}


def get_preference_definition(key: str) -> PreferenceDefinition | None:
    return PREFERENCE_REGISTRY.get(key)


def hotel_preference_catalog() -> list[dict[str, Any]]:
    return _catalog(HOTEL_PREFERENCE_REGISTRY)


def flight_preference_catalog() -> list[dict[str, Any]]:
    return _catalog(FLIGHT_PREFERENCE_REGISTRY)


def itinerary_preference_catalog() -> list[dict[str, Any]]:
    return _catalog(ITINERARY_PREFERENCE_REGISTRY)


def _catalog(
    registry: dict[str, PreferenceDefinition],
) -> list[dict[str, Any]]:
    return [
        {
            "key": definition.key,
            "value_kind": definition.value_kind,
            "multi_value": definition.multi_value,
            "allowed_values": list(definition.allowed_values),
            "description": definition.description,
        }
        for definition in registry.values()
    ]


def inject_registered_preference(
    target: dict[str, Any],
    key: str,
    value: Any,
) -> bool:
    definition = get_preference_definition(key)
    if definition is None:
        return False
    normalized = _normalize_value(definition, value)
    if normalized is None:
        return False
    for injection in definition.injection_targets:
        injected_value = (
            injection.constant_value if injection.use_constant else normalized
        )
        _write_path(
            target,
            injection.path,
            injected_value,
            injection.merge_strategy,
        )
    return True


def _normalize_value(
    definition: PreferenceDefinition,
    value: Any,
) -> Any | None:
    if definition.value_kind == "boolean":
        return value if isinstance(value, bool) else None
    if definition.value_kind == "string":
        if not isinstance(value, str) or not value.strip():
            return None
        normalized = value.strip().lower() if definition.allowed_values else value.strip()
        if definition.allowed_values and normalized not in definition.allowed_values:
            return None
        return normalized
    values = value if isinstance(value, list) else [value]
    normalized = [item.strip() for item in values if isinstance(item, str) and item.strip()]
    return list(dict.fromkeys(normalized)) or None


def _write_path(
    target: dict[str, Any],
    path: tuple[str, ...],
    value: Any,
    strategy: MergeStrategy,
) -> None:
    parent = target
    for segment in path[:-1]:
        child = parent.get(segment)
        if not isinstance(child, dict):
            child = {}
            parent[segment] = child
        parent = child

    key = path[-1]
    if strategy == "setdefault":
        parent.setdefault(key, deepcopy(value))
        return
    if strategy == "append_unique":
        existing = parent.get(key)
        existing_values = existing if isinstance(existing, list) else []
        incoming_values = value if isinstance(value, list) else [value]
        parent[key] = list(
            dict.fromkeys([*existing_values, *incoming_values])
        )
        return
    parent[key] = deepcopy(value)
