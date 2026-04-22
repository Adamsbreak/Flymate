from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from tools.activity_search import search_activities as provider_search_activities
from tools.amap_api import (
    geocode_address_amap as provider_geocode_address,
    plan_route_amap as provider_plan_route,
    reverse_geocode_amap as provider_reverse_geocode,
)
from tools.flight_search import search_flights as provider_search_flights
from tools.hotel_search import search_hotels as provider_search_hotels
from tools.llm_api import chat_completion as provider_chat_completion
from tools.places_search import search_places as provider_search_places
from tools.provider_status import get_provider_status as provider_status
from tools.weather_api import get_weather as provider_get_weather


@dataclass
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


def serialize_models(items: list[Any]) -> list[dict[str, Any]]:
    return [item.model_dump() if hasattr(item, "model_dump") else item for item in items]


def tool_get_weather(args: dict[str, Any]) -> dict[str, Any]:
    city = str(args["city"])
    date = str(args["date"])
    return provider_get_weather(city, date).to_dict()


def tool_search_flights(args: dict[str, Any]) -> dict[str, Any]:
    flights = provider_search_flights(
        departure_city=str(args["departure_city"]),
        arrival_city=str(args["arrival_city"]),
        date=str(args["date"]),
        cabin_class=str(args.get("cabin_class", "economy")),
        count=int(args.get("count", 6)),
        adults=int(args.get("adults", 1)),
    )
    return {"flights": serialize_models(flights)}


def tool_search_hotels(args: dict[str, Any]) -> dict[str, Any]:
    hotels = provider_search_hotels(
        city=str(args["city"]),
        check_in=str(args["check_in"]),
        check_out=str(args["check_out"]),
        style=str(args.get("style", "comfort")),
        adults=int(args.get("adults", 1)),
        room_quantity=int(args.get("room_quantity", 1)),
        max_price=float(args["max_price"]) if args.get("max_price") not in (None, "") else None,
        sort=str(args.get("sort", "rate_desc")),
        hotel_stars=str(args.get("hotel_stars", "")),
        poi_name=str(args.get("poi_name", "")),
    )
    return {"hotels": serialize_models(hotels)}


def tool_search_activities(args: dict[str, Any]) -> dict[str, Any]:
    activities = provider_search_activities(
        city=str(args["city"]),
        interests=[str(item) for item in args.get("interests", [])],
        slot=str(args.get("slot", "")),
        indoor_friendly=bool(args.get("indoor_friendly", False)),
        limit=int(args.get("limit", 8)),
        anchor_latitude=float(args["anchor_latitude"]) if args.get("anchor_latitude") not in (None, "") else None,
        anchor_longitude=float(args["anchor_longitude"]) if args.get("anchor_longitude") not in (None, "") else None,
        preferred_district=str(args.get("preferred_district", "")),
        area_keywords=[str(item) for item in args.get("area_keywords", [])],
    )
    return {"activities": serialize_models(activities)}


def tool_search_places(args: dict[str, Any]) -> dict[str, Any]:
    places = provider_search_places(
        query=str(args["query"]),
        city=str(args.get("city", "")),
        limit=int(args.get("limit", 5)),
    )
    return {"places": places}


def tool_plan_route(args: dict[str, Any]) -> dict[str, Any]:
    if "origin_address" in args and "destination_address" in args:
        origin = provider_geocode_address(str(args["origin_address"]), city=str(args.get("city", "")))
        destination = provider_geocode_address(str(args["destination_address"]), city=str(args.get("city", "")))
        origin_latitude = origin.get("latitude")
        origin_longitude = origin.get("longitude")
        destination_latitude = destination.get("latitude")
        destination_longitude = destination.get("longitude")
    else:
        origin_latitude = float(args["origin_latitude"])
        origin_longitude = float(args["origin_longitude"])
        destination_latitude = float(args["destination_latitude"])
        destination_longitude = float(args["destination_longitude"])

    if None in (origin_latitude, origin_longitude, destination_latitude, destination_longitude):
        raise ValueError("Unable to resolve route endpoints to coordinates")

    return provider_plan_route(
        origin_latitude=float(origin_latitude),
        origin_longitude=float(origin_longitude),
        destination_latitude=float(destination_latitude),
        destination_longitude=float(destination_longitude),
    )


def tool_geocode_address(args: dict[str, Any]) -> dict[str, Any]:
    return provider_geocode_address(str(args["address"]), city=str(args.get("city", "")))


def tool_reverse_geocode(args: dict[str, Any]) -> dict[str, Any]:
    return provider_reverse_geocode(float(args["latitude"]), float(args["longitude"]))


def tool_provider_status(args: dict[str, Any]) -> dict[str, Any]:
    _ = args
    return provider_status()


def tool_chat_completion(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": provider_chat_completion(
            prompt=str(args["prompt"]),
            system_prompt=str(args.get("system_prompt", "")),
            temperature=float(args["temperature"]) if args.get("temperature") not in (None, "") else None,
            max_tokens=int(args["max_tokens"]) if args.get("max_tokens") not in (None, "") else None,
        )
    }


TOOLS: dict[str, ToolDefinition] = {
    "get_weather": ToolDefinition(
        name="get_weather",
        description="Get weather information for a city and date.",
        input_schema={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Destination city name"},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
            },
            "required": ["city", "date"],
        },
        handler=tool_get_weather,
    ),
    "search_flights": ToolDefinition(
        name="search_flights",
        description="Search flights for a route and date. Uses live providers when configured.",
        input_schema={
            "type": "object",
            "properties": {
                "departure_city": {"type": "string"},
                "arrival_city": {"type": "string"},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                "cabin_class": {"type": "string", "default": "economy"},
                "count": {"type": "integer", "default": 6},
                "adults": {"type": "integer", "default": 1},
            },
            "required": ["departure_city", "arrival_city", "date"],
        },
        handler=tool_search_flights,
    ),
    "search_hotels": ToolDefinition(
        name="search_hotels",
        description="Search hotels for a city and date range. Uses live providers when configured.",
        input_schema={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "check_in": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                "check_out": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                "style": {"type": "string", "default": "comfort"},
                "adults": {"type": "integer", "default": 1},
                "room_quantity": {"type": "integer", "default": 1},
                "max_price": {"type": "number"},
                "sort": {"type": "string", "default": "rate_desc"},
                "hotel_stars": {"type": "string", "default": ""},
                "poi_name": {"type": "string", "default": ""},
            },
            "required": ["city", "check_in", "check_out"],
        },
        handler=tool_search_hotels,
    ),
    "search_activities": ToolDefinition(
        name="search_activities",
        description="Search activities for a city and interests. Uses AMap POIs when configured.",
        input_schema={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "interests": {"type": "array", "items": {"type": "string"}, "default": []},
                "slot": {"type": "string", "default": ""},
                "indoor_friendly": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "default": 8},
                "anchor_latitude": {"type": "number"},
                "anchor_longitude": {"type": "number"},
                "preferred_district": {"type": "string", "default": ""},
                "area_keywords": {"type": "array", "items": {"type": "string"}, "default": []},
            },
            "required": ["city"],
        },
        handler=tool_search_activities,
    ),
    "search_places": ToolDefinition(
        name="search_places",
        description="Search places or POIs for a query and city.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "city": {"type": "string", "default": ""},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
        handler=tool_search_places,
    ),
    "plan_route": ToolDefinition(
        name="plan_route",
        description="Plan a walking route between two coordinates or two addresses.",
        input_schema={
            "type": "object",
            "properties": {
                "origin_latitude": {"type": "number"},
                "origin_longitude": {"type": "number"},
                "destination_latitude": {"type": "number"},
                "destination_longitude": {"type": "number"},
                "origin_address": {"type": "string"},
                "destination_address": {"type": "string"},
                "city": {"type": "string", "default": ""},
            },
        },
        handler=tool_plan_route,
    ),
    "geocode_address": ToolDefinition(
        name="geocode_address",
        description="Resolve an address to coordinates.",
        input_schema={
            "type": "object",
            "properties": {
                "address": {"type": "string"},
                "city": {"type": "string", "default": ""},
            },
            "required": ["address"],
        },
        handler=tool_geocode_address,
    ),
    "reverse_geocode": ToolDefinition(
        name="reverse_geocode",
        description="Resolve coordinates to a formatted address and district.",
        input_schema={
            "type": "object",
            "properties": {
                "latitude": {"type": "number"},
                "longitude": {"type": "number"},
            },
            "required": ["latitude", "longitude"],
        },
        handler=tool_reverse_geocode,
    ),
    "provider_status": ToolDefinition(
        name="provider_status",
        description="Show which live/mock providers are configured for MCP tools.",
        input_schema={"type": "object", "properties": {}},
        handler=tool_provider_status,
    ),
    "chat_completion": ToolDefinition(
        name="chat_completion",
        description="Call the configured LLM chat completion endpoint.",
        input_schema={
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "system_prompt": {"type": "string", "default": ""},
                "temperature": {"type": "number"},
                "max_tokens": {"type": "integer"},
            },
            "required": ["prompt"],
        },
        handler=tool_chat_completion,
    ),
}
