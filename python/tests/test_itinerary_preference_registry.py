from __future__ import annotations

from langgraph_travel.preferences import (
    ITINERARY_PREFERENCE_REGISTRY,
    get_preference_definition,
    inject_registered_preference,
    itinerary_preference_catalog,
)


def test_itinerary_registry_declares_supported_contracts() -> None:
    expected = {
        "itinerary.interests",
        "itinerary.pace",
        "itinerary.avoid",
        "itinerary.environment",
        "itinerary.mobility_mode",
        "itinerary.walking_tolerance",
        "itinerary.compact_route",
    }

    assert set(ITINERARY_PREFERENCE_REGISTRY) == expected
    assert {item["key"] for item in itinerary_preference_catalog()} == expected
    assert all(
        definition.domain == "itinerary"
        and definition.consumers == ("itinerary", "critic")
        and definition.injection_targets
        for definition in ITINERARY_PREFERENCE_REGISTRY.values()
    )
    assert get_preference_definition("itinerary.interests").multi_value is True


def test_itinerary_registry_injects_retrieval_and_composition_preferences() -> None:
    target: dict = {}

    assert inject_registered_preference(
        target, "itinerary.interests", ["历史", "美食"]
    )
    assert inject_registered_preference(target, "itinerary.pace", "slow")
    assert inject_registered_preference(target, "itinerary.avoid", ["人多"])
    assert inject_registered_preference(target, "itinerary.environment", "indoor")
    assert inject_registered_preference(
        target, "itinerary.mobility_mode", "walking"
    )
    assert inject_registered_preference(
        target, "itinerary.walking_tolerance", "low"
    )
    assert inject_registered_preference(target, "itinerary.compact_route", True)

    requirement = target["itinerary_requirement"]
    assert target["interests"] == ["历史", "美食"]
    assert target["pace"] == "slow"
    assert target["avoid"] == ["人多"]
    assert target["compact_route"] is True
    assert requirement == {
        "themes": ["历史", "美食"],
        "pace": "slow",
        "avoid": ["人多"],
        "environment": "indoor",
        "mobility_mode": "walking",
        "walking_tolerance": "low",
    }


def test_itinerary_registry_rejects_invalid_or_unknown_values() -> None:
    target: dict = {}

    assert inject_registered_preference(target, "itinerary.pace", "very_slow") is False
    assert inject_registered_preference(target, "itinerary.environment", "雨天") is False
    assert inject_registered_preference(target, "itinerary.unknown", "value") is False
    assert target == {}
