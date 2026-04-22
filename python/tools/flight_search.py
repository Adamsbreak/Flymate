from __future__ import annotations

import random

from loguru import logger

from config.settings import settings
from models.schemas import Flight
from tools.amadeus_api import amadeus_ready, search_flights_live as search_flights_amadeus
from tools.flyai_api import flyai_ready, search_flights_live as search_flights_flyai


AIRLINES = [
    "中国国航",
    "东方航空",
    "南方航空",
    "海南航空",
    "深圳航空",
    "厦门航空",
]


def _seeded_random(*parts: str) -> random.Random:
    return random.Random("|".join(parts))


def search_flights(
    departure_city: str,
    arrival_city: str,
    date: str,
    cabin_class: str = "economy",
    count: int = 6,
    adults: int = 1,
) -> list[Flight]:
    provider = settings.FLIGHT_PROVIDER

    if provider == "flyai":
        return _search_live_or_fallback(
            ready=flyai_ready(),
            provider_name="FlyAI",
            live_fn=lambda: search_flights_flyai(
                departure_city=departure_city,
                arrival_city=arrival_city,
                date=date,
                adults=adults,
                cabin_class=cabin_class,
                count=count,
            ),
            mock_fn=lambda: _search_flights_mock(
                departure_city=departure_city,
                arrival_city=arrival_city,
                date=date,
                cabin_class=cabin_class,
                count=count,
            ),
        )

    if provider == "amadeus":
        return _search_live_or_fallback(
            ready=amadeus_ready(),
            provider_name="Amadeus",
            live_fn=lambda: search_flights_amadeus(
                departure_city=departure_city,
                arrival_city=arrival_city,
                date=date,
                adults=adults,
                cabin_class=cabin_class,
                count=count,
            ),
            mock_fn=lambda: _search_flights_mock(
                departure_city=departure_city,
                arrival_city=arrival_city,
                date=date,
                cabin_class=cabin_class,
                count=count,
            ),
        )

    return _search_flights_mock(
        departure_city=departure_city,
        arrival_city=arrival_city,
        date=date,
        cabin_class=cabin_class,
        count=count,
    )


def _search_live_or_fallback(ready: bool, provider_name: str, live_fn, mock_fn) -> list[Flight]:
    if not ready:
        if settings.ALLOW_MOCK_FALLBACK:
            logger.warning(f"{provider_name} not configured, falling back to mock flights")
            return mock_fn()
        raise RuntimeError(f"{provider_name} flight provider is not configured")

    try:
        return live_fn()
    except Exception as exc:
        if settings.ALLOW_MOCK_FALLBACK:
            logger.warning(f"{provider_name} flight lookup failed, falling back to mock: {exc}")
            return mock_fn()
        raise RuntimeError(f"{provider_name} flight lookup failed: {exc}") from exc


def _search_flights_mock(
    departure_city: str,
    arrival_city: str,
    date: str,
    cabin_class: str = "economy",
    count: int = 6,
) -> list[Flight]:
    rng = _seeded_random(departure_city, arrival_city, date, cabin_class, str(count))
    flights: list[Flight] = []
    for index in range(count):
        airline = AIRLINES[index % len(AIRLINES)]
        stops = rng.choice([0, 0, 1])
        departure_hour = rng.randint(6, 20)
        duration = round(rng.uniform(2.0, 5.0), 1)
        arrival_hour = min(23, departure_hour + max(2, int(duration)))
        base_price = rng.randint(500, 1800)
        flights.append(
            Flight(
                airline=airline,
                flight_no=f"{airline[:2]}{rng.randint(1000, 9999)}",
                departure_city=departure_city,
                arrival_city=arrival_city,
                departure_time=f"{date}T{departure_hour:02d}:00",
                arrival_time=f"{date}T{arrival_hour:02d}:00",
                departure_station=f"{departure_city}机场",
                arrival_station=f"{arrival_city}机场",
                price=float(base_price),
                duration_hours=duration,
                stops=stops,
                cabin_class=cabin_class,
                provider="mock",
            )
        )
    return flights
