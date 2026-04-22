from __future__ import annotations

from typing import Any

from models.schemas import Activity, Flight, Hotel
from mcp_registry import TOOLS


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    tool = TOOLS.get(name)
    if tool is None:
        raise ValueError(f"Unknown MCP tool: {name}")
    return tool.handler(arguments or {})


def get_weather(city: str, date: str) -> dict[str, Any]:
    return call_tool("get_weather", {"city": city, "date": date})


def chat_completion(
    prompt: str,
    system_prompt: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    payload = call_tool(
        "chat_completion",
        {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )
    return str(payload.get("content", ""))


def search_flights(
    departure_city: str,
    arrival_city: str,
    date: str,
    cabin_class: str = "economy",
    count: int = 6,
    adults: int = 1,
) -> list[Flight]:
    payload = call_tool(
        "search_flights",
        {
            "departure_city": departure_city,
            "arrival_city": arrival_city,
            "date": date,
            "cabin_class": cabin_class,
            "count": count,
            "adults": adults,
        },
    )
    return [Flight.model_validate(item) for item in payload.get("flights", [])]


def search_hotels(
    city: str,
    check_in: str,
    check_out: str,
    style: str = "comfort",
    adults: int = 1,
    room_quantity: int = 1,
    max_price: float | None = None,
    sort: str = "rate_desc",
    hotel_stars: str = "",
    poi_name: str = "",
) -> list[Hotel]:
    payload = call_tool(
        "search_hotels",
        {
            "city": city,
            "check_in": check_in,
            "check_out": check_out,
            "style": style,
            "adults": adults,
            "room_quantity": room_quantity,
            "max_price": max_price,
            "sort": sort,
            "hotel_stars": hotel_stars,
            "poi_name": poi_name,
        },
    )
    return [Hotel.model_validate(item) for item in payload.get("hotels", [])]


def search_activities(
    city: str,
    interests: list[str] | None = None,
    slot: str = "",
    indoor_friendly: bool = False,
    limit: int = 8,
    anchor_latitude: float | None = None,
    anchor_longitude: float | None = None,
    preferred_district: str = "",
    area_keywords: list[str] | None = None,
) -> list[Activity]:
    payload = call_tool(
        "search_activities",
        {
            "city": city,
            "interests": interests or [],
            "slot": slot,
            "indoor_friendly": indoor_friendly,
            "limit": limit,
            "anchor_latitude": anchor_latitude,
            "anchor_longitude": anchor_longitude,
            "preferred_district": preferred_district,
            "area_keywords": area_keywords or [],
        },
    )
    return [Activity.model_validate(item) for item in payload.get("activities", [])]


def search_places(query: str, city: str = "", limit: int = 5) -> list[dict[str, Any]]:
    payload = call_tool("search_places", {"query": query, "city": city, "limit": limit})
    return [dict(item) for item in payload.get("places", [])]


def plan_route(
    origin_latitude: float | None = None,
    origin_longitude: float | None = None,
    destination_latitude: float | None = None,
    destination_longitude: float | None = None,
    origin_address: str = "",
    destination_address: str = "",
    city: str = "",
) -> dict[str, Any]:
    arguments: dict[str, Any]
    if origin_address and destination_address:
        arguments = {
            "origin_address": origin_address,
            "destination_address": destination_address,
            "city": city,
        }
    else:
        arguments = {
            "origin_latitude": origin_latitude,
            "origin_longitude": origin_longitude,
            "destination_latitude": destination_latitude,
            "destination_longitude": destination_longitude,
        }
    return call_tool("plan_route", arguments)


def geocode_address(address: str, city: str = "") -> dict[str, Any]:
    return call_tool("geocode_address", {"address": address, "city": city})


def reverse_geocode(latitude: float, longitude: float) -> dict[str, Any]:
    return call_tool("reverse_geocode", {"latitude": latitude, "longitude": longitude})


def provider_status() -> dict[str, Any]:
    return call_tool("provider_status", {})
