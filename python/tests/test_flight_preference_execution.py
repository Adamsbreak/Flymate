from __future__ import annotations

from langgraph_travel.adapters import DomesticFlightAPIAdapter
from langgraph_travel.scoring import rank_round_trip_flights
from models.schemas import Flight
from tools.provider_result import ProviderResult


def _flight(
    flight_no: str,
    *,
    airline: str,
    hour: int,
    stops: int,
    reverse: bool = False,
) -> Flight:
    departure_city, arrival_city = ("长春", "上海") if reverse else ("上海", "长春")
    return Flight(
        airline=airline,
        flight_no=flight_no,
        departure_city=departure_city,
        arrival_city=arrival_city,
        departure_time=f"2026-08-03T{hour:02d}:00:00",
        arrival_time=f"2026-08-03T{(hour + 3) % 24:02d}:00:00",
        price=800,
        duration_hours=3,
        stops=stops,
        provider="test",
    )


def test_domestic_adapter_uses_registered_cabin_class(monkeypatch) -> None:
    cabin_classes: list[str] = []

    def fake_search(**kwargs):
        cabin_classes.append(kwargs["cabin_class"])
        return ProviderResult(
            status="ok",
            provider="test",
            data=[],
            confidence=1.0,
        )

    monkeypatch.setattr(
        "langgraph_travel.adapters.domestic.search_flights_with_result",
        fake_search,
    )
    monkeypatch.setattr(
        "langgraph_travel.adapters.domestic.tool_cache.get_or_set",
        lambda _key, loader: loader(),
    )

    DomesticFlightAPIAdapter().search_round_trip_flights(
        departure_city="上海",
        destination_city="长春",
        start_date="2026-08-03",
        end_date="2026-08-05",
        people_count=1,
        preferences={
            "flight_requirement": {
                "api_search": {"cabin_class": "business"}
            }
        },
    )

    assert cabin_classes == ["business", "business"]


def test_flight_preferences_change_candidate_ranking() -> None:
    preferred_outbound = _flight(
        "MU001",
        airline="东方航空",
        hour=9,
        stops=0,
    )
    other_outbound = _flight(
        "XX001",
        airline="其他航空",
        hour=1,
        stops=1,
    )
    preferred_return = _flight(
        "MU002",
        airline="东方航空",
        hour=14,
        stops=0,
        reverse=True,
    )
    other_return = _flight(
        "XX002",
        airline="其他航空",
        hour=1,
        stops=1,
        reverse=True,
    )
    preferences = {
        "flight_requirement": {
            "ranking": {
                "preferred_airlines": ["东方航空"],
                "prefer_direct": True,
                "avoid_red_eye": True,
                "departure_time_window": "morning",
                "return_time_window": "afternoon",
            }
        }
    }

    candidates = rank_round_trip_flights(
        [other_outbound, preferred_outbound],
        [other_return, preferred_return],
        people_count=1,
        budget_total=5000,
        preferences=preferences,
    )

    assert candidates[0]["outbound"]["flight_no"] == "MU001"
    assert candidates[0]["return"]["flight_no"] == "MU002"
