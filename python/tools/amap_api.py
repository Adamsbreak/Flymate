from __future__ import annotations

from typing import Any

import httpx

from config.settings import settings


def amap_ready() -> bool:
    return settings.MAPS_PROVIDER == "amap" and bool(settings.AMAP_API_KEY)


def search_places_amap(query: str, city: str = "", limit: int = 5) -> list[dict[str, Any]]:
    payload = _get(
        "/v3/place/text",
        {
            "keywords": query,
            "city": city,
            "citylimit": "true" if city else "false",
            "offset": max(1, min(limit, 20)),
            "page": 1,
            "extensions": "all",
            "children": 0,
            "output": "JSON",
        },
    )

    places: list[dict[str, Any]] = []
    for poi in payload.get("pois", [])[:limit]:
        latitude, longitude = _parse_location(poi.get("location", ""))
        biz_ext = poi.get("biz_ext") or {}
        type_names = [item.strip() for item in str(poi.get("type", "")).split(";") if item.strip()]
        places.append(
            {
                "name": poi.get("name", ""),
                "address": _format_address(poi),
                "rating": _parse_float(biz_ext.get("rating")),
                "user_rating_count": None,
                "latitude": latitude,
                "longitude": longitude,
                "types": type_names,
                "provider": "amap",
                "price": _parse_float(biz_ext.get("cost")),
                "cityname": poi.get("cityname", city),
                "adname": poi.get("adname", ""),
                "type": poi.get("type", ""),
                "poi_id": poi.get("id", ""),
            }
        )
    return places


def search_places_nearby_amap(
    query: str,
    latitude: float,
    longitude: float,
    city: str = "",
    radius_meters: int = 4000,
    limit: int = 5,
) -> list[dict[str, Any]]:
    payload = _get(
        "/v3/place/around",
        {
            "keywords": query,
            "location": f"{longitude:.6f},{latitude:.6f}",
            "radius": max(500, min(radius_meters, 50000)),
            "sortrule": "distance",
            "offset": max(1, min(limit, 20)),
            "page": 1,
            "extensions": "all",
            "output": "JSON",
            "city": city,
        },
    )

    places: list[dict[str, Any]] = []
    for poi in payload.get("pois", [])[:limit]:
        latitude_value, longitude_value = _parse_location(poi.get("location", ""))
        biz_ext = poi.get("biz_ext") or {}
        type_names = [item.strip() for item in str(poi.get("type", "")).split(";") if item.strip()]
        places.append(
            {
                "name": poi.get("name", ""),
                "address": _format_address(poi),
                "rating": _parse_float(biz_ext.get("rating")),
                "user_rating_count": None,
                "latitude": latitude_value,
                "longitude": longitude_value,
                "types": type_names,
                "provider": "amap",
                "price": _parse_float(biz_ext.get("cost")),
                "cityname": poi.get("cityname", city),
                "adname": poi.get("adname", ""),
                "type": poi.get("type", ""),
                "poi_id": poi.get("id", ""),
                "distance_m": _parse_float(poi.get("distance")),
            }
        )
    return places


def plan_route_amap(
    origin_latitude: float,
    origin_longitude: float,
    destination_latitude: float,
    destination_longitude: float,
) -> dict[str, Any]:
    payload = _get(
        "/v3/direction/walking",
        {
            "origin": f"{origin_longitude:.6f},{origin_latitude:.6f}",
            "destination": f"{destination_longitude:.6f},{destination_latitude:.6f}",
            "output": "JSON",
        },
    )

    route = payload.get("route") or {}
    paths = route.get("paths") or []
    if not paths:
        return {
            "provider": "amap",
            "distance_m": 0,
            "distance_km": 0.0,
            "duration_seconds": 0,
            "duration_minutes": 0,
            "steps": [],
            "summary": "",
        }

    first_path = paths[0]
    distance_m = int(float(first_path.get("distance") or 0))
    duration_seconds = int(float(first_path.get("duration") or 0))
    steps = [
        step.get("instruction", "")
        for step in (first_path.get("steps") or [])[:3]
        if step.get("instruction")
    ]
    distance_km = round(distance_m / 1000, 1)
    duration_minutes = max(1, round(duration_seconds / 60)) if duration_seconds else 0
    summary = f"步行约 {duration_minutes} 分钟 / {distance_km} km" if distance_m and duration_seconds else ""

    return {
        "provider": "amap",
        "distance_m": distance_m,
        "distance_km": distance_km,
        "duration_seconds": duration_seconds,
        "duration_minutes": duration_minutes,
        "steps": steps,
        "summary": summary,
    }


def reverse_geocode_amap(latitude: float, longitude: float) -> dict[str, Any]:
    payload = _get(
        "/v3/geocode/regeo",
        {
            "location": f"{longitude:.6f},{latitude:.6f}",
            "extensions": "base",
            "output": "JSON",
        },
    )
    regeocode = payload.get("regeocode") or {}
    component = regeocode.get("addressComponent") or {}
    return {
        "formatted_address": regeocode.get("formatted_address", ""),
        "province": component.get("province", ""),
        "city": component.get("city", ""),
        "district": component.get("district", ""),
        "township": component.get("township", ""),
    }


def geocode_address_amap(address: str, city: str = "") -> dict[str, Any]:
    payload = _get(
        "/v3/geocode/geo",
        {
            "address": address,
            "city": city,
            "output": "JSON",
        },
    )
    geocodes = payload.get("geocodes") or []
    if not geocodes:
        return {"latitude": None, "longitude": None, "formatted_address": address}

    first = geocodes[0]
    latitude, longitude = _parse_location(first.get("location", ""))
    return {
        "latitude": latitude,
        "longitude": longitude,
        "formatted_address": first.get("formatted_address", address),
        "province": first.get("province", ""),
        "city": first.get("city", ""),
        "district": first.get("district", ""),
    }


def _get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=20) as client:
        response = client.get(
            f"{settings.AMAP_BASE_URL}{path}",
            params={"key": settings.AMAP_API_KEY, **params},
        )
        response.raise_for_status()
        payload = response.json()

    if str(payload.get("status")) != "1":
        info = payload.get("info") or "Unknown AMap error"
        raise RuntimeError(info)

    return payload


def _parse_location(value: str) -> tuple[float | None, float | None]:
    if not value or "," not in value:
        return None, None
    longitude_raw, latitude_raw = value.split(",", 1)
    return _parse_float(latitude_raw), _parse_float(longitude_raw)


def _parse_float(value: Any) -> float | None:
    try:
        if value in ("", None, []):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_address(poi: dict[str, Any]) -> str:
    pieces = [poi.get("pname", ""), poi.get("cityname", ""), poi.get("adname", ""), poi.get("address", "")]
    deduped: list[str] = []
    for piece in pieces:
        text = str(piece).strip()
        if text and text not in deduped:
            deduped.append(text)
    return "".join(deduped)
