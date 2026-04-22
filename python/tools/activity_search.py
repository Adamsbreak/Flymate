from __future__ import annotations

import random
from collections import OrderedDict

from config.settings import settings
from models.schemas import Activity
from tools.amap_api import search_places_nearby_amap
from tools.places_search import search_places


MOCK_CITY_ACTIVITIES: dict[str, list[dict[str, object]]] = {
    "北京": [
        {"name": "故宫博物院", "category": "history", "price": 60, "hours": 3.0, "slot": "morning"},
        {"name": "王府井步行街", "category": "shopping", "price": 0, "hours": 2.0, "slot": "afternoon"},
        {"name": "簋街晚餐", "category": "food", "price": 180, "hours": 1.5, "slot": "evening"},
    ],
    "上海": [
        {"name": "外滩", "category": "sightseeing", "price": 0, "hours": 2.0, "slot": "morning"},
        {"name": "上海博物馆", "category": "history", "price": 0, "hours": 2.0, "slot": "afternoon"},
        {"name": "南京路晚餐", "category": "food", "price": 160, "hours": 1.5, "slot": "evening"},
    ],
    "default": [
        {"name": "城市地标景点", "category": "sightseeing", "price": 0, "hours": 2.0, "slot": "morning"},
        {"name": "城市博物馆", "category": "history", "price": 50, "hours": 2.0, "slot": "afternoon"},
        {"name": "本地特色餐厅", "category": "food", "price": 120, "hours": 1.5, "slot": "evening"},
    ],
}

INTEREST_CATEGORY_MAP = {
    "美食": "food",
    "food": "food",
    "历史": "history",
    "历史人文": "history",
    "history": "history",
    "艺术": "art",
    "art": "art",
    "自然": "nature",
    "户外": "nature",
    "sport": "nature",
    "nature": "nature",
    "购物": "shopping",
    "shopping": "shopping",
    "拍照": "sightseeing",
    "打卡": "sightseeing",
    "photo": "sightseeing",
    "休闲": "relaxation",
    "放松": "relaxation",
    "spa": "relaxation",
    "relaxation": "relaxation",
}

INTEREST_QUERY_MAP = {
    "food": ["本地菜", "特色餐厅", "小吃街", "咖啡馆"],
    "history": ["博物馆", "历史街区", "古迹", "纪念馆"],
    "art": ["美术馆", "艺术中心", "展览馆", "创意园"],
    "nature": ["公园", "绿道", "湖滨", "植物园"],
    "shopping": ["商场", "步行街", "市集"],
    "sightseeing": ["地标景点", "观景台", "城市地标"],
    "relaxation": ["SPA", "茶馆", "温泉"],
}

SLOT_QUERY_MAP = {
    "morning": {
        True: ["博物馆", "美术馆", "茶馆"],
        False: ["城市地标", "公园", "湖滨"],
    },
    "afternoon": {
        True: ["博物馆", "商场", "展览馆"],
        False: ["观景台", "步行街", "公园"],
    },
    "evening": {
        True: ["特色餐厅", "演出", "SPA"],
        False: ["夜景", "本地菜", "步行街"],
    },
}

CATEGORY_DEFAULTS = {
    "food": {"duration": 1.5, "price": 120},
    "history": {"duration": 2.5, "price": 60},
    "art": {"duration": 2.0, "price": 100},
    "nature": {"duration": 2.5, "price": 20},
    "shopping": {"duration": 2.0, "price": 0},
    "sightseeing": {"duration": 2.0, "price": 40},
    "relaxation": {"duration": 2.0, "price": 220},
}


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
    if settings.MAPS_PROVIDER == "amap" and settings.AMAP_API_KEY:
        try:
            live_results = _search_activities_live(
                city=city,
                interests=interests or [],
                slot=slot or "afternoon",
                indoor_friendly=indoor_friendly,
                limit=limit,
                anchor_latitude=anchor_latitude,
                anchor_longitude=anchor_longitude,
                preferred_district=preferred_district,
                area_keywords=area_keywords or [],
            )
            if live_results:
                return live_results
            if not settings.ALLOW_MOCK_FALLBACK:
                return []
        except Exception:
            if not settings.ALLOW_MOCK_FALLBACK:
                return []

    return _search_activities_mock(city=city, interests=interests or [], slot=slot)


def _search_activities_live(
    city: str,
    interests: list[str],
    slot: str,
    indoor_friendly: bool,
    limit: int,
    anchor_latitude: float | None,
    anchor_longitude: float | None,
    preferred_district: str,
    area_keywords: list[str],
) -> list[Activity]:
    queries = _build_queries(interests=interests, slot=slot, indoor_friendly=indoor_friendly, area_keywords=area_keywords)
    collected: OrderedDict[str, Activity] = OrderedDict()
    search_limit = max(4, min(limit, 8))
    radius = 2800 if slot == "morning" else 3800

    for query in queries:
        if anchor_latitude is not None and anchor_longitude is not None:
            nearby_results = search_places_nearby_amap(
                query=query,
                latitude=anchor_latitude,
                longitude=anchor_longitude,
                city=city,
                radius_meters=radius,
                limit=search_limit,
            )
            _append_places(collected, nearby_results, city=city, slot=slot, query=query, limit=limit)

        if len(collected) < limit:
            broad_results = search_places(query=query, city=city, limit=search_limit)
            _append_places(collected, broad_results, city=city, slot=slot, query=query, limit=limit)

        if len(collected) >= limit:
            break

    results = list(collected.values())
    if preferred_district:
        results.sort(key=lambda item: 1 if item.district == preferred_district else 0, reverse=True)
    return results[:limit]


def _append_places(
    collected: OrderedDict[str, Activity],
    places: list[dict],
    city: str,
    slot: str,
    query: str,
    limit: int,
) -> None:
    for place in places:
        name = (place.get("name") or "").strip()
        if not name:
            continue
        key = f"{name}|{place.get('address', '')}"
        if key in collected:
            continue
        collected[key] = _place_to_activity(place=place, city=city, slot=slot, query=query)
        if len(collected) >= limit:
            return


def _search_activities_mock(city: str, interests: list[str], slot: str) -> list[Activity]:
    templates = MOCK_CITY_ACTIVITIES.get(city, MOCK_CITY_ACTIVITIES["default"])
    if slot:
        templates = [item for item in templates if item["slot"] == slot] or templates
    rng = random.Random(f"{city}|{slot}|{'/'.join(interests)}")

    results: list[Activity] = []
    for template in templates:
        results.append(
            Activity(
                name=str(template["name"]),
                category=str(template["category"]),
                location=city,
                address=f"{city}示例地点",
                duration_hours=float(template["hours"]),
                price=float(template["price"]),
                rating=round(rng.uniform(7.8, 9.4), 1),
                description=f"{city} - {template['name']}",
                time_slot=str(template["slot"]),
                provider="mock",
            )
        )

    return results


def _build_queries(interests: list[str], slot: str, indoor_friendly: bool, area_keywords: list[str]) -> list[str]:
    queries: list[str] = []
    queries.extend(SLOT_QUERY_MAP.get(slot, SLOT_QUERY_MAP["afternoon"])[indoor_friendly])

    for raw_interest in interests:
        normalized = INTEREST_CATEGORY_MAP.get(str(raw_interest).strip().lower())
        if not normalized:
            normalized = INTEREST_CATEGORY_MAP.get(str(raw_interest).strip())
        if normalized:
            queries.extend(INTEREST_QUERY_MAP.get(normalized, []))

    for area in area_keywords[:2]:
        text = str(area).strip()
        if not text:
            continue
        queries.append(text)
        for query in queries[:3]:
            queries.append(f"{text}{query}")

    deduped: list[str] = []
    for query in queries:
        if query and query not in deduped:
            deduped.append(query)
    return deduped[:6]


def _place_to_activity(place: dict, city: str, slot: str, query: str) -> Activity:
    category = _infer_category(query=query, place=place)
    defaults = CATEGORY_DEFAULTS.get(category, CATEGORY_DEFAULTS["sightseeing"])
    address = str(place.get("address") or city)
    district = str(place.get("adname") or "")
    return Activity(
        name=str(place.get("name") or query),
        category=category,
        location=district or address or city,
        address=address,
        district=district,
        duration_hours=defaults["duration"],
        price=_normalize_price(place.get("price"), category),
        rating=_normalize_rating(place.get("rating")),
        description=f"{city} - {query}",
        time_slot=slot,
        latitude=place.get("latitude"),
        longitude=place.get("longitude"),
        provider=str(place.get("provider") or "mock"),
    )


def _infer_category(query: str, place: dict) -> str:
    combined = " ".join([query, str(place.get("type") or ""), " ".join(place.get("types") or [])]).lower()
    if any(keyword in combined for keyword in ["餐", "吃", "food", "coffee", "咖啡", "restaurant"]):
        return "food"
    if any(keyword in combined for keyword in ["博物馆", "古迹", "纪念馆", "museum", "history"]):
        return "history"
    if any(keyword in combined for keyword in ["美术馆", "艺术", "展览", "gallery", "art"]):
        return "art"
    if any(keyword in combined for keyword in ["公园", "湖", "绿地", "park", "nature"]):
        return "nature"
    if any(keyword in combined for keyword in ["商场", "购物", "步行街", "mall", "shopping"]):
        return "shopping"
    if any(keyword in combined for keyword in ["spa", "温泉", "茶馆", "relax"]):
        return "relaxation"
    return "sightseeing"


def _normalize_rating(value: object) -> float:
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return 8.3
    if rating <= 5:
        rating *= 2
    return max(6.0, min(round(rating, 1), 10.0))


def _normalize_price(value: object, category: str) -> float:
    try:
        if value not in ("", None):
            return max(0.0, round(float(value), 2))
    except (TypeError, ValueError):
        pass
    return float(CATEGORY_DEFAULTS.get(category, CATEGORY_DEFAULTS["sightseeing"])["price"])
