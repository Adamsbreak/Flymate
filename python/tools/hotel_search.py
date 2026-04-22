from __future__ import annotations

import random

from loguru import logger

from config.settings import settings
from models.schemas import Hotel
from tools.amadeus_api import amadeus_ready, search_hotels_live as search_hotels_amadeus
from tools.flyai_api import flyai_ready, search_hotels_live as search_hotels_flyai


CITY_HOTEL_DATA: dict[str, list[dict[str, object]]] = {
    "北京": [
        {"name": "王府井高端酒店", "star": 4.5, "base_price": 780, "amenities": ["WiFi", "早餐", "健身房"]},
        {"name": "金融街商务酒店", "star": 5.0, "base_price": 1080, "amenities": ["WiFi", "泳池", "行政酒廊"]},
        {"name": "国贸舒适酒店", "star": 4.0, "base_price": 620, "amenities": ["WiFi", "早餐", "洗衣房"]},
    ],
    "上海": [
        {"name": "外滩景观酒店", "star": 4.5, "base_price": 880, "amenities": ["WiFi", "早餐", "江景"]},
        {"name": "静安豪华酒店", "star": 5.0, "base_price": 1180, "amenities": ["WiFi", "泳池", "行政酒廊"]},
        {"name": "徐汇精选酒店", "star": 4.0, "base_price": 660, "amenities": ["WiFi", "早餐", "地铁步行可达"]},
    ],
    "default": [
        {"name": "城市中心舒适酒店", "star": 4.0, "base_price": 560, "amenities": ["WiFi", "早餐", "交通便利"]},
        {"name": "商务精选酒店", "star": 4.5, "base_price": 720, "amenities": ["WiFi", "健身房", "洗衣房"]},
        {"name": "城市轻奢酒店", "star": 3.5, "base_price": 420, "amenities": ["WiFi", "停车场", "近商圈"]},
    ],
}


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
    provider = settings.HOTEL_PROVIDER

    if provider == "flyai":
        return _search_live_or_fallback(
            ready=flyai_ready(),
            provider_name="FlyAI",
            live_fn=lambda: search_hotels_flyai(
                city=city,
                check_in=check_in,
                check_out=check_out,
                adults=adults,
                room_quantity=room_quantity,
                max_price=max_price,
                sort=sort,
                hotel_stars=hotel_stars,
                poi_name=poi_name,
            ),
            mock_fn=lambda: _search_hotels_mock(city=city, check_in=check_in, check_out=check_out, style=style),
        )

    if provider == "amadeus":
        return _search_live_or_fallback(
            ready=amadeus_ready(),
            provider_name="Amadeus",
            live_fn=lambda: search_hotels_amadeus(
                city=city,
                check_in=check_in,
                check_out=check_out,
                adults=adults,
                room_quantity=room_quantity,
            ),
            mock_fn=lambda: _search_hotels_mock(city=city, check_in=check_in, check_out=check_out, style=style),
        )

    return _search_hotels_mock(city=city, check_in=check_in, check_out=check_out, style=style)


def _search_live_or_fallback(ready: bool, provider_name: str, live_fn, mock_fn) -> list[Hotel]:
    if not ready:
        if settings.ALLOW_MOCK_FALLBACK:
            logger.warning(f"{provider_name} not configured, falling back to mock hotels")
            return mock_fn()
        raise RuntimeError(f"{provider_name} hotel provider is not configured")

    try:
        return live_fn()
    except Exception as exc:
        if settings.ALLOW_MOCK_FALLBACK:
            logger.warning(f"{provider_name} hotel lookup failed, falling back to mock: {exc}")
            return mock_fn()
        raise RuntimeError(f"{provider_name} hotel lookup failed: {exc}") from exc


def _search_hotels_mock(city: str, check_in: str, check_out: str, style: str = "comfort") -> list[Hotel]:
    templates = CITY_HOTEL_DATA.get(city, CITY_HOTEL_DATA["default"])
    style_multiplier = {
        "budget": 0.75,
        "comfort": 1.0,
        "luxury": 1.45,
        "adventure": 0.85,
        "cultural": 0.95,
        "relaxation": 1.15,
    }
    multiplier = style_multiplier.get(style, 1.0)
    rng = random.Random(f"{city}|{check_in}|{check_out}|{style}")

    results: list[Hotel] = []
    for template in templates:
        noise = rng.uniform(0.88, 1.12)
        results.append(
            Hotel(
                name=str(template["name"]),
                city=city,
                address=f"{city}示例酒店地址",
                district="中心城区",
                star_rating=float(template["star"]),
                user_rating=round(rng.uniform(7.8, 9.4), 1),
                price_per_night=round(float(template["base_price"]) * multiplier * noise, 2),
                amenities=list(template["amenities"]),
                distance_to_center_km=round(rng.uniform(0.3, 5.0), 1),
                provider="mock",
                brand_name="示例酒店品牌",
            )
        )

    return sorted(results, key=lambda hotel: hotel.price_per_night)
