from __future__ import annotations

import json
import re
from datetime import datetime
from math import asin, cos, radians, sin, sqrt
from difflib import SequenceMatcher

from models.schemas import Activity, Flight, Hotel
from tools.activity_search import search_activities
from tools.flight_search import search_flights_with_result
from tools.hotel_search import search_hotels_with_result
from tools.llm_api import chat_completion
from tools.places_search import search_places
from tools.amap_api import amap_ready, geocode_address_amap

from langgraph_travel.cache import cache_key, tool_cache


class DomesticFlightAPIAdapter:
    def search_round_trip_flights(
        self,
        departure_city: str,
        destination_city: str,
        start_date: str,
        end_date: str,
        people_count: int,
        preferences: dict | None = None,
    ) -> dict:
        preferences = preferences or {}
        outbound = tool_cache.get_or_set(
            cache_key(
                "flight",
                departure_city=departure_city,
                arrival_city=destination_city,
                date=start_date,
                people_count=people_count,
            ),
            lambda: search_flights_with_result(
                departure_city=departure_city,
                arrival_city=destination_city,
                date=start_date,
                adults=people_count,
                count=8,
                cabin_class="economy",
            ),
        )
        inbound = tool_cache.get_or_set(
            cache_key(
                "flight",
                departure_city=destination_city,
                arrival_city=departure_city,
                date=end_date,
                people_count=people_count,
            ),
            lambda: search_flights_with_result(
                departure_city=destination_city,
                arrival_city=departure_city,
                date=end_date,
                adults=people_count,
                count=8,
                cabin_class="economy",
            ),
        )
        return {
            "outbound": outbound.data,
            "return": inbound.data,
            "provider_results": {
                "outbound": outbound.model_dump(exclude={"data"}),
                "return": inbound.model_dump(exclude={"data"}),
            },
        }


class DomesticHotelAPIAdapter:
    def search_hotels(
        self,
        city: str,
        check_in: str,
        check_out: str,
        people_count: int,
        area_preference: str | None = None,
        budget_per_night: float | None = None,
        preferences: dict | None = None,
    ) -> dict:
        preferences = preferences or {}
        requirement = preferences.get("hotel_requirement") or {}
        api_search = requirement.get("api_search") or {}
        filters = requirement.get("filters") or {}
        style = "budget" if preferences.get("price_sensitivity") == "high" else "comfort"
        sort = api_search.get("sort") or ("price_asc" if preferences.get("price_sensitivity") == "high" else "rate_desc")
        search_max_price = api_search.get("max_price") or filters.get("max_price_per_night")
        poi_name = api_search.get("poi_name") or area_preference or ""
        keywords = api_search.get("keywords") or []
        bed_types = api_search.get("bed_types") or []
        result = tool_cache.get_or_set(
            cache_key(
                "hotel",
                city=city,
                check_in=check_in,
                check_out=check_out,
                people_count=people_count,
                poi_name=poi_name,
                keywords=",".join(keywords),
                bed_types=",".join(bed_types),
                budget_per_night=round(float(search_max_price or 0), 2),
                style=style,
                sort=sort,
            ),
            lambda: search_hotels_with_result(
                city=city,
                check_in=check_in,
                check_out=check_out,
                style=style,
                adults=people_count,
                room_quantity=max(1, (people_count + 1) // 2),
                max_price=search_max_price,
                sort=sort,
                hotel_stars=str(api_search.get("hotel_stars") or ""),
                hotel_types=str(api_search.get("hotel_types") or ""),
                keywords=keywords,
                hotel_bed_types=bed_types,
                poi_name=poi_name,
            ),
        )
        hotels = self._enrich_hotel_distance_to_anchor(result.data, city, poi_name)
        if self._should_trigger_amap_fallback(hotels, preferences, poi_name):
            hotels = self._amap_hotel_fallback(
                hotels=hotels,
                city=city,
                check_in=check_in,
                check_out=check_out,
                people_count=people_count,
                poi_name=poi_name,
                radius_km=float(filters.get("max_anchor_distance_km") or 3.0),
                budget_per_night=budget_per_night,
            )
        return {"hotels": hotels, "provider_result": result.model_dump(exclude={"data"})}

    @staticmethod
    def _enrich_hotel_distance_to_anchor(hotels: list[Hotel], city: str, poi_name: str) -> list[Hotel]:
        if not hotels or not poi_name or not amap_ready():
            return hotels
        anchor = tool_cache.get_or_set(
            cache_key("geocode", city=city, address=f"{city}{poi_name}"),
            lambda: geocode_address_amap(f"{city}{poi_name}", city=city),
        )
        anchor_lat = anchor.get("latitude")
        anchor_lng = anchor.get("longitude")
        if anchor_lat is None or anchor_lng is None:
            return hotels
        enriched: list[Hotel] = []
        for hotel in hotels:
            item = hotel.model_copy(deep=True)
            lat = item.latitude
            lng = item.longitude
            if (lat is None or lng is None) and item.address:
                geo = tool_cache.get_or_set(
                    cache_key("geocode", city=city, address=item.address or item.name),
                    lambda item=item: geocode_address_amap(item.address or item.name, city=city),
                )
                lat = geo.get("latitude")
                lng = geo.get("longitude")
                item.latitude = lat
                item.longitude = lng
            if lat is not None and lng is not None:
                item.distance_to_center_km = round(_haversine_km(float(lat), float(lng), float(anchor_lat), float(anchor_lng)), 1)
            enriched.append(item)
        return enriched

    @staticmethod
    def _should_trigger_amap_fallback(hotels: list[Hotel], preferences: dict, poi_name: str) -> bool:
        requirement = preferences.get("hotel_requirement") or {}
        filters = requirement.get("filters") or {}
        radius = float(filters.get("max_anchor_distance_km") or 0)
        user_has_location_hard = bool(poi_name and radius)
        if not user_has_location_hard:
            return False
        if not hotels:
            return True
        missing_geo = [hotel for hotel in hotels if hotel.latitude is None and hotel.longitude is None and hotel.distance_to_center_km <= 0]
        verified = [hotel for hotel in hotels if hotel.distance_to_center_km > 0 and hotel.distance_to_center_km <= radius]
        top_distance = hotels[0].distance_to_center_km if hotels else 0
        return (
            len(verified) / max(len(hotels), 1) < 0.3
            or len(missing_geo) / max(len(hotels), 1) > 0.4
            or (top_distance > 0 and top_distance > radius)
        )

    def _amap_hotel_fallback(
        self,
        hotels: list[Hotel],
        city: str,
        check_in: str,
        check_out: str,
        people_count: int,
        poi_name: str,
        radius_km: float,
        budget_per_night: float | None,
    ) -> list[Hotel]:
        if not amap_ready() or not poi_name:
            return hotels
        anchor = geocode_address_amap(f"{city}{poi_name}", city=city)
        anchor_lat = anchor.get("latitude")
        anchor_lng = anchor.get("longitude")
        if anchor_lat is None or anchor_lng is None:
            return hotels

        places = search_places(query=f"{poi_name} 酒店", city=city, limit=8)
        enriched: list[Hotel] = []
        existing_names = {hotel.name for hotel in hotels}
        for place in places:
            name = str(place.get("name") or "").strip()
            if not name or name in existing_names or _looks_non_lodging(place):
                continue
            lat = place.get("latitude")
            lng = place.get("longitude")
            if lat is None or lng is None:
                continue
            distance = round(_haversine_km(float(lat), float(lng), float(anchor_lat), float(anchor_lng)), 2)
            if distance > radius_km:
                continue
            price_match = self._find_flyai_price_match(city, check_in, check_out, people_count, poi_name, name, budget_per_night)
            if price_match:
                item = price_match.model_copy(deep=True)
                item.latitude = float(lat)
                item.longitude = float(lng)
                item.distance_to_center_km = distance
                item.address = str(place.get("address") or item.address)
                item.provider = "amap_flyai_enriched"
                enriched.append(item)
            else:
                enriched.append(
                    Hotel(
                        name=name,
                        city=city,
                        address=str(place.get("address") or ""),
                        district=str(place.get("adname") or ""),
                        star_rating=3.0,
                        user_rating=float(place.get("rating") or 8.0) if str(place.get("rating") or "").replace(".", "", 1).isdigit() else 8.0,
                        price_per_night=0,
                        amenities=["高德地理召回"],
                        distance_to_center_km=distance,
                        provider="amap_geo_only",
                        latitude=float(lat),
                        longitude=float(lng),
                    )
                )
        return enriched + hotels

    @staticmethod
    def _find_flyai_price_match(
        city: str,
        check_in: str,
        check_out: str,
        people_count: int,
        poi_name: str,
        hotel_name: str,
        budget_per_night: float | None,
    ) -> Hotel | None:
        try:
            result = search_hotels_with_result(
                city=city,
                check_in=check_in,
                check_out=check_out,
                adults=people_count,
                room_quantity=max(1, (people_count + 1) // 2),
                max_price=budget_per_night,
                keywords=[hotel_name],
                poi_name=poi_name,
            )
        except Exception:
            return None
        best = None
        best_score = 0.0
        normalized = _normalize_hotel_name(hotel_name)
        for candidate in result.data:
            score = SequenceMatcher(None, normalized, _normalize_hotel_name(candidate.name)).ratio()
            if normalized in _normalize_hotel_name(candidate.name) or _normalize_hotel_name(candidate.name) in normalized:
                score = max(score, 0.75)
            if score > best_score:
                best = candidate
                best_score = score
        return best if best is not None and best_score >= 0.70 and best.price_per_night > 0 else None


class DomesticItineraryAPIAdapter:
    def generate_itinerary(
        self,
        destination_city: str,
        days: int,
        interests: list[str],
        pace: str,
        hotel_area: str | None = None,
        arrival_time: str | None = None,
        return_time: str | None = None,
        preferences: dict | None = None,
    ) -> dict:
        daily_plan: list[dict] = []
        keywords = interests or ["美食", "景点"]
        if hotel_area:
            keywords = [hotel_area] + keywords
        for day in range(1, max(days, 1) + 1):
            slot_plan = self._one_day(destination_city, day, keywords, pace)
            if day == 1 and arrival_time:
                slot_plan["notes"].append(f"已考虑抵达时间：{arrival_time}")
            if day == days and return_time:
                slot_plan["notes"].append(f"已考虑返程时间：{return_time}")
            daily_plan.append(slot_plan)
        return {"daily_plan": daily_plan, "raw": {"source": "amap_poi_rules"}}

    @staticmethod
    def _one_day(city: str, day: int, interests: list[str], pace: str) -> dict:
        slots = ["morning", "afternoon", "evening"]
        activities: list[Activity] = []
        for slot in slots:
            batch = []
            for interest in interests[:3]:
                try:
                    batch = tool_cache.get_or_set(
                        cache_key("activity", city=city, interest=interest, slot=slot),
                        lambda interest=interest, slot=slot: search_activities(city=city, interests=[interest], slot=slot, limit=3),
                    )
                except Exception:
                    batch = []
                if batch:
                    break
            if batch:
                activities.append(batch[0])
        if not activities:
            places = tool_cache.get_or_set(
                cache_key("places", city=city, query=f"{city}热门景点", limit=3),
                lambda: search_places(query=f"{city}热门景点", city=city, limit=3),
            )
            for place in places[:3]:
                activities.append(
                    Activity(
                        name=str(place.get("name") or "城市漫步"),
                        city=city if hasattr(Activity, "city") else "",
                        category="sightseeing",
                        address=str(place.get("address") or ""),
                        district=str(place.get("adname") or ""),
                        latitude=place.get("latitude"),
                        longitude=place.get("longitude"),
                        provider="amap_place_fallback",
                    )
                )
        return {
            "day": day,
            "city": city,
            "main_area": activities[0].district if activities else city,
            "pace": pace or "轻松",
            "activities": [activity.model_dump() for activity in activities[: 2 if pace == "轻松" else 3]],
            "notes": [],
        }


class DomesticItineraryAPIAdapter:
    def generate_itinerary(
        self,
        destination_city: str,
        days: int,
        interests: list[str],
        pace: str,
        hotel_area: str | None = None,
        arrival_time: str | None = None,
        return_time: str | None = None,
        preferences: dict | None = None,
    ) -> dict:
        interest_brief = self._collect_interest_queries(destination_city, days, interests, pace, preferences or {})
        keywords = interest_brief.get("poi_queries") or interests or ["美食", "景点"]
        area_keywords = interest_brief.get("area_queries") or []
        if hotel_area:
            keywords = [hotel_area] + keywords
            area_keywords = [hotel_area] + area_keywords

        daily_plan: list[dict] = []
        used_activity_keys: set[str] = set()
        for day in range(1, max(days, 1) + 1):
            slot_plan = self._one_day(
                destination_city,
                day,
                keywords,
                pace,
                allowed_slots=self._allowed_slots(day, days, arrival_time, return_time),
                used_activity_keys=used_activity_keys,
                area_keywords=area_keywords,
            )
            if day == 1 and arrival_time:
                slot_plan["notes"].append(f"已考虑抵达时间：{arrival_time}")
            if day == days and return_time:
                slot_plan["notes"].append(f"已考虑返程时间：{return_time}")
            daily_plan.append(slot_plan)

        return {
            "daily_plan": daily_plan,
            "raw": {
                "source": "llm_interest_amap_poi_rules" if interest_brief.get("source") == "llm" else "amap_poi_rules",
                "interest_brief": interest_brief,
            },
        }

    @staticmethod
    def _collect_interest_queries(city: str, days: int, interests: list[str], pace: str, preferences: dict) -> dict:
        fallback = {
            "source": "rules",
            "themes": interests or ["本地美食", "经典景点", "城市漫步"],
            "poi_queries": _dedupe_texts((interests or []) + ["本地美食", "热门景点", "博物馆", "公园"]),
            "area_queries": [],
        }
        try:
            prompt = (
                "你是旅行规划中的兴趣点召回助手。请只输出 JSON，不要输出解释。\n"
                "任务：根据城市、天数和用户兴趣，给出可用于地图检索的粗粒度搜索词。\n"
                "要求：不要编造门票、营业状态、实时热度或路线；真实 POI 必须由地图 provider 返回。\n"
                "JSON schema: {\"themes\": string[], \"poi_queries\": string[], \"area_queries\": string[]}。\n"
                f"城市：{city}\n天数：{days}\n节奏：{pace}\n用户兴趣：{interests or []}\n偏好：{preferences}\n"
            )
            raw = chat_completion(
                prompt,
                system_prompt="你只负责生成地图检索关键词，不能把未验证地点当成事实。",
                temperature=0.2,
                max_tokens=600,
            )
            data = _parse_json_object(raw)
        except Exception:
            return fallback
        poi_queries = _dedupe_texts(data.get("poi_queries") or [])
        if not poi_queries:
            return fallback
        return {
            "source": "llm",
            "themes": _dedupe_texts(data.get("themes") or [])[:8],
            "poi_queries": poi_queries[:12],
            "area_queries": _dedupe_texts(data.get("area_queries") or [])[:6],
        }

    @staticmethod
    def _allowed_slots(day: int, days: int, arrival_time: str | None, return_time: str | None) -> list[str]:
        slots = ["morning", "afternoon", "evening"]
        if day == 1:
            arrival = _parse_datetime(arrival_time)
            if arrival:
                if arrival.hour >= 18:
                    slots = []
                elif arrival.hour >= 13:
                    slots = ["evening"]
                elif arrival.hour >= 10:
                    slots = ["afternoon", "evening"]
        if day == days:
            ret = _parse_datetime(return_time)
            if ret:
                if ret.hour < 10:
                    slots = []
                elif ret.hour < 14:
                    slots = [slot for slot in slots if slot == "morning"]
                elif ret.hour < 18:
                    slots = [slot for slot in slots if slot in {"morning", "afternoon"}]
        return slots

    @staticmethod
    def _one_day(
        city: str,
        day: int,
        interests: list[str],
        pace: str,
        allowed_slots: list[str],
        used_activity_keys: set[str],
        area_keywords: list[str],
    ) -> dict:
        activities: list[Activity] = []
        for slot in allowed_slots:
            batch: list[Activity] = []
            for interest in interests[:6]:
                try:
                    batch = tool_cache.get_or_set(
                        cache_key("activity", city=city, interest=interest, slot=slot, areas=",".join(area_keywords[:3])),
                        lambda interest=interest, slot=slot: search_activities(
                            city=city,
                            interests=[interest],
                            slot=slot,
                            limit=5,
                            area_keywords=area_keywords,
                        ),
                    )
                except Exception:
                    batch = []
                batch = [activity for activity in batch if _activity_key(activity) not in used_activity_keys]
                if batch:
                    break
            if batch:
                selected = batch[0]
                used_activity_keys.add(_activity_key(selected))
                activities.append(selected)

        if not activities and allowed_slots:
            places = tool_cache.get_or_set(
                cache_key("places", city=city, query=f"{city}热门景点", limit=5),
                lambda: search_places(query=f"{city}热门景点", city=city, limit=5),
            )
            for place in places:
                key = f"{place.get('name')}|{place.get('address')}"
                if key in used_activity_keys:
                    continue
                used_activity_keys.add(key)
                activities.append(
                    Activity(
                        name=str(place.get("name") or "城市漫步"),
                        category="sightseeing",
                        address=str(place.get("address") or ""),
                        district=str(place.get("adname") or ""),
                        latitude=place.get("latitude"),
                        longitude=place.get("longitude"),
                        provider="amap_place_fallback",
                    )
                )
                if len(activities) >= 3:
                    break

        return {
            "day": day,
            "city": city,
            "main_area": activities[0].district if activities else city,
            "pace": pace or "轻松",
            "activities": [activity.model_dump() for activity in activities[: 2 if pace == "轻松" else 3]],
            "notes": [],
        }


def calc_nights(start: str | None, end: str | None, default: int = 3) -> int:
    if not start or not end:
        return default
    try:
        return max((datetime.strptime(end, "%Y-%m-%d") - datetime.strptime(start, "%Y-%m-%d")).days, 1)
    except ValueError:
        return default


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    radius_km = 6371.0
    dlat = radians(lat2 - lat1)
    dlng = radians(lng2 - lng1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlng / 2) ** 2
    return 2 * radius_km * asin(sqrt(a))


def _normalize_hotel_name(value: str) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def _looks_non_lodging(place: dict) -> bool:
    text = " ".join(str(place.get(key) or "") for key in ["name", "type", "types"])
    negative = ["餐饮", "停车", "写字楼", "商场", "景区", "公司", "银行", "学校"]
    return any(keyword in text for keyword in negative)
def _parse_json_object(value: str) -> dict:
    text = str(value or "").strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        text = match.group(0)
    data = json.loads(text)
    return data if isinstance(data, dict) else {}


def _dedupe_texts(values: list) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def _parse_datetime(value: str | None) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"]:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _activity_key(activity: Activity) -> str:
    return f"{activity.name}|{activity.address}"
