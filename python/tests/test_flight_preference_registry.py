from __future__ import annotations

from langgraph_travel.preferences import (
    FLIGHT_PREFERENCE_REGISTRY,
    flight_preference_catalog,
    get_preference_definition,
    inject_registered_preference,
)


def test_flight_preference_registry_declares_supported_contracts() -> None:
    expected = {
        "flight.airline",
        "flight.cabin_class",
        "flight.departure_time_window",
        "flight.return_time_window",
        "flight.avoid_red_eye",
        "flight.prefer_direct",
    }

    assert set(FLIGHT_PREFERENCE_REGISTRY) == expected
    assert {item["key"] for item in flight_preference_catalog()} == expected
    assert all(
        definition.domain == "flight"
        and definition.consumers == ("flight", "critic")
        and definition.injection_targets
        for definition in FLIGHT_PREFERENCE_REGISTRY.values()
    )
    assert get_preference_definition("flight.airline").multi_value is True


def test_flight_registry_injects_api_and_ranking_preferences() -> None:
    target: dict = {}

    assert inject_registered_preference(target, "flight.airline", ["东方航空"])
    assert inject_registered_preference(target, "flight.cabin_class", "business")
    assert inject_registered_preference(
        target, "flight.departure_time_window", "morning"
    )
    assert inject_registered_preference(target, "flight.avoid_red_eye", True)
    assert inject_registered_preference(target, "flight.prefer_direct", True)

    requirement = target["flight_requirement"]
    assert requirement["api_search"] == {"cabin_class": "business"}
    assert requirement["ranking"] == {
        "preferred_airlines": ["东方航空"],
        "departure_time_window": "morning",
        "avoid_red_eye": True,
        "prefer_direct": True,
    }


def test_flight_registry_rejects_invalid_or_unknown_values() -> None:
    target: dict = {}

    assert inject_registered_preference(target, "flight.prefer_direct", "yes") is False
    assert inject_registered_preference(target, "flight.cabin_class", "公务舱") is False
    assert inject_registered_preference(target, "flight.unknown", "value") is False
    assert target == {}
