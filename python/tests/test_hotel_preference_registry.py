from __future__ import annotations

from langgraph_travel.preferences import (
    HOTEL_PREFERENCE_REGISTRY,
    get_preference_definition,
    hotel_preference_catalog,
    inject_registered_preference,
)


def test_hotel_preference_registry_declares_supported_contracts() -> None:
    expected = {
        "hotel.brand",
        "hotel.area",
        "hotel.star_rating",
        "hotel.type",
        "hotel.bed_type",
        "hotel.amenities",
        "hotel.quiet",
        "hotel.safe_at_night",
        "hotel.subway_access",
        "hotel.new_hotel",
        "hotel.avoid_remote_area",
        "hotel.review_keywords",
        "hotel.negative_review_avoid",
    }

    assert set(HOTEL_PREFERENCE_REGISTRY) == expected
    assert all(
        definition.domain == "hotel"
        and definition.consumers == ("hotel", "critic")
        and definition.injection_targets
        for definition in HOTEL_PREFERENCE_REGISTRY.values()
    )
    assert get_preference_definition("hotel.brand").multi_value is True
    assert get_preference_definition("flight.airline").domain == "flight"
    assert {item["key"] for item in hotel_preference_catalog()} == expected


def test_registry_injects_search_filter_and_ranking_preferences() -> None:
    target: dict = {}

    assert inject_registered_preference(target, "hotel.brand", ["全季", "希尔顿"])
    assert inject_registered_preference(target, "hotel.amenities", ["健身房"])
    assert inject_registered_preference(target, "hotel.subway_access", True)
    assert inject_registered_preference(target, "hotel.area", "人民广场")

    requirement = target["hotel_requirement"]
    assert requirement["api_search"]["keywords"] == ["全季", "希尔顿"]
    assert requirement["filters"]["brand_aliases"] == ["全季", "希尔顿"]
    assert requirement["filters"]["require_brand_match"] is False
    assert requirement["filters"]["required_amenities"] == ["健身房"]
    assert requirement["ranking"]["prefer_subway_access"] is True
    assert target["hotel_preference"] == "人民广场"


def test_registry_deduplicates_multi_value_injections_and_rejects_unknown_key() -> None:
    target = {
        "hotel_requirement": {
            "api_search": {"keywords": ["全季"]},
            "filters": {"brand_aliases": ["全季"]},
        }
    }

    assert inject_registered_preference(target, "hotel.brand", ["全季", "希尔顿"])
    assert target["hotel_requirement"]["api_search"]["keywords"] == [
        "全季",
        "希尔顿",
    ]
    assert inject_registered_preference(target, "hotel.unknown", "value") is False
    assert inject_registered_preference(target, "hotel.quiet", "yes") is False
