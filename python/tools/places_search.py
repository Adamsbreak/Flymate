from __future__ import annotations

import random

import httpx

from config.settings import settings
from tools.amap_api import amap_ready, search_places_amap


def search_places(query: str, city: str = "", limit: int = 5) -> list[dict]:
    if settings.MAPS_PROVIDER == "amap" and amap_ready():
        try:
            return search_places_amap(query=query, city=city, limit=limit)
        except Exception:
            if not settings.ALLOW_MOCK_FALLBACK:
                return []

    if settings.MAPS_PROVIDER == "google" and settings.GOOGLE_MAPS_API_KEY:
        try:
            return _search_places_google(query=query, city=city, limit=limit)
        except Exception:
            if not settings.ALLOW_MOCK_FALLBACK:
                return []

    if settings.MAPS_PROVIDER != "mock" and not settings.ALLOW_MOCK_FALLBACK:
        return []

    return _search_places_mock(query=query, city=city, limit=limit)


def _search_places_google(query: str, city: str = "", limit: int = 5) -> list[dict]:
    text_query = f"{query} {city}".strip()
    with httpx.Client(timeout=20) as client:
        response = client.post(
            "https://places.googleapis.com/v1/places:searchText",
            headers={
                "X-Goog-Api-Key": settings.GOOGLE_MAPS_API_KEY,
                "X-Goog-FieldMask": settings.GOOGLE_MAPS_FIELD_MASK,
                "Content-Type": "application/json",
            },
            json={
                "textQuery": text_query,
                "pageSize": max(1, min(limit, 10)),
                "languageCode": "zh-CN",
            },
        )
        response.raise_for_status()
        payload = response.json()

    results: list[dict] = []
    for place in payload.get("places", [])[:limit]:
        display_name = (place.get("displayName") or {}).get("text", "")
        location = place.get("location") or {}
        results.append(
            {
                "name": display_name,
                "address": place.get("formattedAddress", ""),
                "rating": place.get("rating"),
                "user_rating_count": place.get("userRatingCount"),
                "latitude": location.get("latitude"),
                "longitude": location.get("longitude"),
                "types": place.get("types", []),
                "provider": "google",
                "price": None,
                "cityname": city,
                "adname": "",
                "type": ",".join(place.get("types", [])),
                "poi_id": place.get("id", ""),
            }
        )
    return results


def _search_places_mock(query: str, city: str = "", limit: int = 5) -> list[dict]:
    base_city = city or "目的地"
    rng = random.Random(f"{query}|{city}|{limit}")
    results = []
    for index in range(limit):
        results.append(
            {
                "name": f"{base_city}{query}候选点位{index + 1}",
                "address": f"{base_city}核心区域 {index + 1} 号",
                "rating": round(rng.uniform(4.0, 4.8), 1),
                "user_rating_count": rng.randint(50, 3000),
                "latitude": round(rng.uniform(-90, 90), 6),
                "longitude": round(rng.uniform(-180, 180), 6),
                "types": ["point_of_interest"],
                "provider": "mock",
                "price": None,
                "cityname": city or base_city,
                "adname": "",
                "type": "point_of_interest",
                "poi_id": "",
            }
        )
    return results
