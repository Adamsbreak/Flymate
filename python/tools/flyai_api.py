from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import json
import locale
import os
import platform
import re
import secrets
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from config.settings import settings
from models.schemas import Flight, Hotel


def flyai_ready() -> bool:
    return bool(settings.FLYAI_API_KEY and settings.FLYAI_BASE_URL and settings.FLYAI_SIGN_SECRET)


def search_flights_live(
    departure_city: str,
    arrival_city: str,
    date: str,
    adults: int = 1,
    cabin_class: str = "economy",
    count: int = 6,
) -> list[Flight]:
    _ = adults
    payload = _call_tool(
        "search_flight",
        {
            "origin": _normalize_city_name(departure_city),
            "destination": _normalize_city_name(arrival_city),
            "depDate": date,
            "seatClassName": _normalize_cabin_class(cabin_class),
            "sortType": 2,
            "limit": max(1, min(count, 10)),
        },
    )
    items = (((payload.get("data") or {}).get("itemList")) or [])[:count]
    return [flight for item in items if (flight := _parse_flight_item(item, departure_city, arrival_city))]


def search_hotels_live(
    city: str,
    check_in: str,
    check_out: str,
    adults: int = 1,
    room_quantity: int = 1,
    sort: str = "rate_desc",
    max_price: float | None = None,
    hotel_stars: str = "",
    hotel_types: str = "",
    keywords: list[str] | None = None,
    hotel_bed_types: list[str] | None = None,
    poi_name: str = "",
) -> list[Hotel]:
    _ = adults
    _ = room_quantity
    arguments: dict[str, Any] = {
        "destName": _normalize_city_name(city),
        "checkInDate": check_in,
        "checkOutDate": check_out,
        "sort": sort,
        "limit": 12,
    }
    if max_price is not None and max_price > 0:
        arguments["maxPrice"] = round(float(max_price), 2)
    if hotel_stars:
        arguments["hotelStars"] = hotel_stars
    if hotel_types:
        arguments["hotelTypes"] = hotel_types
    if keywords:
        arguments["keywords"] = [str(item) for item in keywords if str(item).strip()]
    if hotel_bed_types:
        arguments["hotelBedTypes"] = [str(item) for item in hotel_bed_types if str(item).strip()]
    if poi_name:
        arguments["poiName"] = poi_name

    payload = _call_tool("search_hotels", arguments)
    items = (((payload.get("data") or {}).get("itemList")) or [])[:12]
    return [hotel for item in items if (hotel := _parse_hotel_item(item, city))]


def _call_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if not flyai_ready():
        raise RuntimeError("FlyAI provider is not configured")

    url = _build_mcp_url()
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    headers = _build_headers(url, body)

    with httpx.Client(timeout=30) as client:
        response = client.post(url, content=body, headers=headers)
        response.raise_for_status()
        payload = response.json()

    if "error" in payload:
        error = payload.get("error") or {}
        raise RuntimeError(error.get("message") or f"FlyAI RPC error: {payload}")

    result = payload.get("result") or payload
    if isinstance(result, dict) and result.get("isError"):
        structured = result.get("structuredContent")
        message = _extract_text_content(result.get("content") or [])
        raise RuntimeError(message or json.dumps(structured, ensure_ascii=False))

    if isinstance(result, dict):
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured

        text = _extract_text_content(result.get("content") or [])
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
            return {"message": text}

        return result

    raise RuntimeError(f"Unexpected FlyAI response: {payload}")


def _build_headers(url: str, body: bytes) -> dict[str, str]:
    authorization = f"Bearer {settings.FLYAI_API_KEY}"
    timestamp = str(int(time.time() * 1000))
    nonce = secrets.token_hex(16)
    pathname = urlparse(url).path or "/"
    body_hash = hashlib.sha256(body).hexdigest()
    auth_hash = hashlib.sha256(authorization.encode("utf-8")).hexdigest()
    message = "\n".join(["POST", pathname, timestamp, nonce, body_hash, auth_hash]).encode("utf-8")
    signature = base64.urlsafe_b64encode(
        hmac.new(settings.FLYAI_SIGN_SECRET.encode("utf-8"), message, hashlib.sha256).digest()
    ).decode("utf-8").rstrip("=")

    return {
        "Authorization": authorization,
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "multi-agent-travel-planner/1.0",
        "x-ttid": settings.FLYAI_TTID,
        "x-ff-ctx": _build_ff_ctx(),
        "x-flyai-ts": timestamp,
        "x-flyai-sign-ver": "7",
        "x-flyai-sign-alg": "hmac-sha256",
        "x-flyai-nonce": nonce,
        "x-flyai-sign": signature,
    }


def _build_ff_ctx() -> str:
    context = {
        "machine": {
            "platform": platform.system().lower() or "unknown",
            "arch": platform.machine() or "unknown",
            "cpuCount": os.cpu_count() or 1,
            "osType": platform.system() or "unknown",
            "osReleaseMajor": (platform.release() or "").split(".")[0],
            "pythonVersion": platform.python_version(),
        },
        "fingerprint": {
            "locale": _current_locale(),
            "platform": platform.system().lower() or "unknown",
            "userAgent": "multi-agent-travel-planner/1.0",
            "clientSurface": "python",
            "deviceId": _device_id(),
        },
    }
    raw = json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = gzip.compress(raw)
    key = hashlib.sha256(settings.FLYAI_SIGN_SECRET.encode("utf-8")).digest()
    nonce = secrets.token_bytes(12)
    encrypted = AESGCM(key).encrypt(nonce, compressed, None)
    return base64.b64encode(b"\x01" + nonce + encrypted).decode("utf-8")


def _build_mcp_url() -> str:
    base = settings.FLYAI_BASE_URL.rstrip("/")
    path = settings.FLYAI_MCP_PATH if settings.FLYAI_MCP_PATH.startswith("/") else f"/{settings.FLYAI_MCP_PATH}"
    if base.endswith(path):
        return base
    return f"{base}{path}"


def _parse_flight_item(item: dict[str, Any], departure_city: str, arrival_city: str) -> Flight | None:
    journeys = item.get("journeys") or []
    if not journeys:
        return None

    segments = (journeys[0] or {}).get("segments") or []
    if not segments:
        return None

    first = segments[0]
    last = segments[-1]
    airline = str(first.get("marketingTransportName") or "FlyAI")
    flight_no = str(first.get("marketingTransportNo") or item.get("transportNo") or "")

    return Flight(
        airline=airline,
        flight_no=flight_no,
        departure_city=departure_city,
        arrival_city=arrival_city,
        departure_time=str(first.get("depDateTime") or ""),
        arrival_time=str(last.get("arrDateTime") or ""),
        departure_station=str(first.get("depStationShortName") or first.get("depStationName") or ""),
        arrival_station=str(last.get("arrStationShortName") or last.get("arrStationName") or ""),
        price=_parse_price(item.get("ticketPrice")),
        duration_hours=_parse_duration_hours(item.get("totalDuration")),
        stops=max(0, len(segments) - 1),
        cabin_class=str(first.get("seatClassName") or item.get("seatClassName") or "economy").lower(),
        provider="flyai",
        detail_url=str(item.get("jumpUrl") or ""),
    )


def _parse_hotel_item(item: dict[str, Any], city: str) -> Hotel | None:
    name = str(item.get("name") or "").strip()
    if not name:
        return None

    nearby = item.get("interestsPoi") or item.get("interestPoi") or []
    amenities = [str(entry) for entry in nearby[:4] if str(entry).strip()] if isinstance(nearby, list) else []

    return Hotel(
        name=name,
        city=city,
        address=str(item.get("address") or city),
        district=str(item.get("district") or item.get("areaName") or ""),
        star_rating=max(1.0, min(_parse_float(item.get("star"), default=3.0), 5.0)),
        user_rating=max(0.0, min(_parse_float(item.get("rate"), default=8.4), 10.0)),
        price_per_night=_parse_price(item.get("price")),
        amenities=amenities,
        distance_to_center_km=0.0,
        provider="flyai",
        detail_url=str(item.get("detailUrl") or ""),
        latitude=_parse_optional_float(item.get("latitude")),
        longitude=_parse_optional_float(item.get("longitude")),
        brand_name=str(item.get("brandName") or ""),
        opening_year=_parse_optional_int(item.get("openingYear") or item.get("openYear") or item.get("openDate")),
        renovation_year=_parse_optional_int(item.get("renovationYear") or item.get("decorateYear") or item.get("renovationDate")),
    )


def _normalize_city_name(value: str) -> str:
    return value.strip().removesuffix("市")


def _normalize_cabin_class(value: str) -> str:
    mapping = {
        "economy": "economy",
        "premium_economy": "economy",
        "business": "business",
        "first": "first",
    }
    return mapping.get(value.strip().lower(), "economy")


def _current_locale() -> str:
    current = locale.getlocale()[0]
    if current:
        return current
    return os.getenv("LANG", "zh_CN")


def _device_id() -> str:
    seed = "|".join(
        [
            platform.system().lower() or "unknown",
            platform.machine() or "unknown",
            platform.release() or "unknown",
            settings.FLYAI_API_KEY[-8:],
        ]
    )
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _extract_text_content(content: list[dict[str, Any]]) -> str:
    texts = [str(item.get("text") or "") for item in content if item.get("type") == "text"]
    return "\n".join(part for part in texts if part).strip()


def _parse_price(value: Any) -> float:
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    text = str(value or "").strip().replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return 0.0
    return round(float(match.group(1)), 2)


def _parse_duration_hours(value: Any) -> float:
    if isinstance(value, (int, float)):
        numeric = float(value)
        return round(numeric / 60, 1) if numeric > 20 else round(numeric, 1)

    text = str(value or "").strip()
    if not text:
        return 0.0
    if text.isdigit():
        numeric = float(text)
        return round(numeric / 60, 1) if numeric > 20 else round(numeric, 1)

    hour_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:小时|h|hr)", text, flags=re.IGNORECASE)
    minute_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:分钟|min|m)", text, flags=re.IGNORECASE)
    if hour_match or minute_match:
        hours = float(hour_match.group(1)) if hour_match else 0.0
        minutes = float(minute_match.group(1)) if minute_match else 0.0
        return round(hours + minutes / 60, 1)

    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return 0.0
    numeric = float(match.group(1))
    return round(numeric / 60, 1) if numeric > 20 else round(numeric, 1)


def _parse_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_optional_float(value: Any) -> float | None:
    try:
        if value in ("", None):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_optional_int(value: Any) -> int | None:
    if value in ("", None):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    match = re.search(r"(\d{4})", text)
    if not match:
        return None
    return int(match.group(1))
