from __future__ import annotations

import re
from datetime import datetime

import httpx

from config.settings import settings
from models.schemas import Flight, Hotel


COMMON_CITY_CODES = {
    "北京": "BJS",
    "上海": "SHA",
    "东京": "TYO",
    "大阪": "OSA",
    "曼谷": "BKK",
    "新加坡": "SIN",
    "首尔": "SEL",
}


def amadeus_ready() -> bool:
    return bool(settings.AMADEUS_CLIENT_ID and settings.AMADEUS_CLIENT_SECRET and settings.AMADEUS_BASE_URL)


def search_flights_live(
    departure_city: str,
    arrival_city: str,
    date: str,
    adults: int = 1,
    cabin_class: str = "economy",
    count: int = 6,
) -> list[Flight]:
    with httpx.Client(timeout=30) as client:
        token = _get_access_token(client)
        origin_code = _resolve_city_code(client, token, departure_city)
        destination_code = _resolve_city_code(client, token, arrival_city)

        response = client.get(
            f"{settings.AMADEUS_BASE_URL}/v2/shopping/flight-offers",
            headers={"Authorization": f"Bearer {token}"},
            params={
                "originLocationCode": origin_code,
                "destinationLocationCode": destination_code,
                "departureDate": date,
                "adults": max(1, adults),
                "travelClass": cabin_class.upper(),
                "currencyCode": settings.AMADEUS_CURRENCY,
                "max": max(1, min(count, 20)),
            },
        )
        response.raise_for_status()
        payload = response.json()

    flights: list[Flight] = []
    for offer in payload.get("data", []):
        itinerary = (offer.get("itineraries") or [{}])[0]
        segments = itinerary.get("segments") or []
        if not segments:
            continue
        first_segment = segments[0]
        last_segment = segments[-1]
        carrier = first_segment.get("carrierCode", "N/A")
        flight_number = f"{carrier}{first_segment.get('number', '')}"
        price = float((offer.get("price") or {}).get("grandTotal", 0) or 0)
        duration = _iso_duration_to_hours(itinerary.get("duration", "PT0H"))
        flights.append(
            Flight(
                airline=carrier,
                flight_no=flight_number,
                departure_city=departure_city,
                arrival_city=arrival_city,
                departure_time=first_segment.get("departure", {}).get("at", ""),
                arrival_time=last_segment.get("arrival", {}).get("at", ""),
                price=price,
                duration_hours=duration,
                stops=max(0, len(segments) - 1),
                cabin_class=cabin_class.lower(),
            )
        )
    return flights


def search_hotels_live(
    city: str,
    check_in: str,
    check_out: str,
    adults: int = 1,
    room_quantity: int = 1,
) -> list[Hotel]:
    with httpx.Client(timeout=30) as client:
        token = _get_access_token(client)
        city_code = _resolve_city_code(client, token, city)

        hotel_list_resp = client.get(
            f"{settings.AMADEUS_BASE_URL}/v1/reference-data/locations/hotels/by-city",
            headers={"Authorization": f"Bearer {token}"},
            params={"cityCode": city_code},
        )
        hotel_list_resp.raise_for_status()
        hotel_list = hotel_list_resp.json().get("data", [])[:12]
        hotel_ids = [item.get("hotelId") for item in hotel_list if item.get("hotelId")]
        if not hotel_ids:
            return []

        offers_resp = client.get(
            f"{settings.AMADEUS_BASE_URL}/v3/shopping/hotel-offers",
            headers={"Authorization": f"Bearer {token}"},
            params={
                "hotelIds": ",".join(hotel_ids[:10]),
                "adults": max(1, adults),
                "checkInDate": check_in,
                "checkOutDate": check_out,
                "roomQuantity": max(1, room_quantity),
                "currency": settings.AMADEUS_CURRENCY,
            },
        )
        offers_resp.raise_for_status()
        offers_payload = offers_resp.json()

    nights = max((_parse_date(check_out) - _parse_date(check_in)).days, 1)
    hotels: list[Hotel] = []
    for hotel_offer in offers_payload.get("data", []):
        hotel_data = hotel_offer.get("hotel") or {}
        offers = hotel_offer.get("offers") or []
        if not offers:
            continue
        offer = offers[0]
        total_price = float((offer.get("price") or {}).get("total", 0) or 0)
        star_raw = hotel_data.get("rating") or 3
        try:
            star_rating = float(star_raw)
        except (TypeError, ValueError):
            star_rating = 3.0
        address_lines = ((hotel_data.get("address") or {}).get("lines") or [])
        amenities = hotel_data.get("amenities") or []
        hotels.append(
            Hotel(
                name=hotel_data.get("name", "Amadeus Hotel"),
                city=city,
                address=", ".join(address_lines),
                star_rating=star_rating,
                user_rating=8.2,
                price_per_night=round(total_price / nights, 2),
                amenities=amenities[:8],
                distance_to_center_km=0.0,
            )
        )
    return hotels


def _get_access_token(client: httpx.Client) -> str:
    response = client.post(
        f"{settings.AMADEUS_BASE_URL}/v1/security/oauth2/token",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "client_credentials",
            "client_id": settings.AMADEUS_CLIENT_ID,
            "client_secret": settings.AMADEUS_CLIENT_SECRET,
        },
    )
    response.raise_for_status()
    payload = response.json()
    return payload["access_token"]


def _resolve_city_code(client: httpx.Client, token: str, city: str) -> str:
    if city in COMMON_CITY_CODES:
        return COMMON_CITY_CODES[city]

    response = client.get(
        f"{settings.AMADEUS_BASE_URL}/v1/reference-data/locations",
        headers={"Authorization": f"Bearer {token}"},
        params={"subType": "CITY,AIRPORT", "keyword": city, "page[limit]": 1},
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") or []
    if not data:
        raise ValueError(f"Could not resolve city code for {city}")
    first = data[0]
    return first.get("iataCode") or (first.get("address") or {}).get("cityCode") or city


def _iso_duration_to_hours(value: str) -> float:
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?", value or "")
    if not match:
        return 0.0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    return round(hours + minutes / 60, 1)


def _parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")
