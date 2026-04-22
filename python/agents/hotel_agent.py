from __future__ import annotations

import asyncio
import math
import re
from datetime import datetime

from loguru import logger

from mcp_client import geocode_address, reverse_geocode, search_hotels, search_places
from models.schemas import Hotel, HotelSearchResult, TravelPlanState

from .base_agent import BaseAgent


BRAND_KEYWORDS = [
    "万豪",
    "marriott",
    "jw marriott",
    "希尔顿",
    "hilton",
    "凯悦",
    "hyatt",
    "洲际",
    "intercontinental",
    "香格里拉",
    "shangri-la",
    "朗廷",
    "langham",
    "四季",
    "four seasons",
    "瑰丽",
    "rosewood",
    "假日",
    "holiday inn",
    "亚朵",
]

HOSTEL_KEYWORDS = ["青旅", "青年旅社", "hostel", "capsule", "胶囊"]
SUBWAY_KEYWORDS = ["地铁", "地铁口", "近地铁", "靠近地铁"]
AIRPORT_KEYWORDS = ["机场", "空港"]
STATION_KEYWORDS = ["火车站", "高铁站", "站附近", "站边"]
CENTER_KEYWORDS = ["市中心", "中心城区", "核心区", "商圈"]


class HotelAgent(BaseAgent):
    name = "HotelAgent"

    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        pref = state.preferences
        dest = state.selected_destination
        if pref is None or dest is None:
            raise ValueError("Missing preference or destination")

        nights = self._calc_nights(pref.start_date, pref.end_date)
        room_count = max(1, (pref.num_travelers + 1) // 2)
        nightly_budget = pref.budget * 0.4 / max(nights, 1) / room_count
        preference_profile = await asyncio.to_thread(self._build_preference_profile, pref.notes, dest.city)

        search_jobs = [
            asyncio.to_thread(
                search_hotels,
                city=dest.city,
                check_in=pref.start_date,
                check_out=pref.end_date,
                style=pref.travel_style.value,
                adults=pref.num_travelers,
                room_quantity=room_count,
                max_price=round(nightly_budget * 1.7, 2),
                sort=self._preferred_sort(pref.travel_style.value, nightly_budget),
                hotel_stars=self._preferred_star_filter(pref.travel_style.value, nightly_budget),
                poi_name=str(preference_profile["primary_area"]),
            )
        ]
        if preference_profile["primary_area"]:
            search_jobs.append(
                asyncio.to_thread(
                    search_hotels,
                    city=dest.city,
                    check_in=pref.start_date,
                    check_out=pref.end_date,
                    style=pref.travel_style.value,
                    adults=pref.num_travelers,
                    room_quantity=room_count,
                    max_price=round(nightly_budget * 1.9, 2),
                    sort=self._preferred_sort(pref.travel_style.value, nightly_budget),
                    hotel_stars=self._preferred_star_filter(pref.travel_style.value, nightly_budget),
                )
            )

        batches = await asyncio.gather(*search_jobs, return_exceptions=True)
        hotels = self._merge_hotels(batches)
        hotels = await asyncio.to_thread(self._enrich_hotels, hotels, dest.city, preference_profile)

        recommended = self._best_hotel(
            hotels=hotels,
            nightly_budget=nightly_budget,
            style=pref.travel_style.value,
            preference_profile=preference_profile,
        )
        total = (recommended.price_per_night * nights * room_count) if recommended else 0.0

        if not hotels:
            message = "Real-time hotel search did not return reliable results for the selected city."
            if message not in state.error_messages:
                state.error_messages.append(message)

        state.hotel_result = HotelSearchResult(
            hotels=hotels,
            recommended=recommended,
            total_nights=nights,
            total_hotel_cost=total,
        )
        logger.info(f"[{self.name}] selected hotel total: {total:.0f}")
        return state

    @staticmethod
    def _calc_nights(start: str, end: str) -> int:
        try:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            return max((end_dt - start_dt).days, 1)
        except (ValueError, TypeError):
            return 3

    @staticmethod
    def _preferred_sort(style: str, nightly_budget: float) -> str:
        if style == "budget" or nightly_budget < 280:
            return "price_asc"
        return "rate_desc"

    @staticmethod
    def _preferred_star_filter(style: str, nightly_budget: float) -> str:
        if style == "luxury" or nightly_budget >= 1000:
            return "4,5"
        if style in {"comfort", "relaxation"} or nightly_budget >= 500:
            return "3,4,5"
        if style == "budget":
            return "2,3,4"
        return ""

    @classmethod
    def _build_preference_profile(cls, notes: str, city: str) -> dict[str, object]:
        note_text = str(notes or "").strip()
        normalized = note_text.lower()
        brands = [brand for brand in BRAND_KEYWORDS if brand in normalized]
        area_keywords = cls._extract_area_keywords(note_text)
        area_anchor = cls._resolve_area_anchor(city, area_keywords)
        avoid_hostel = any(keyword in note_text.lower() for keyword in ["不要青旅", "不要青年旅社", "不要hostel", "不要胶囊"])
        if not avoid_hostel:
            avoid_hostel = not any(keyword in note_text for keyword in ["青旅也可以", "青年旅社也可以", "胶囊也可以"])

        return {
            "raw_notes": note_text,
            "brands": brands,
            "area_keywords": area_keywords,
            "primary_area": area_keywords[0] if area_keywords else "",
            "area_anchor": area_anchor,
            "prefer_center": any(keyword in note_text for keyword in CENTER_KEYWORDS),
            "prefer_subway": any(keyword in note_text for keyword in SUBWAY_KEYWORDS),
            "prefer_airport": any(keyword in note_text for keyword in AIRPORT_KEYWORDS),
            "prefer_station": any(keyword in note_text for keyword in STATION_KEYWORDS),
            "avoid_hostel": avoid_hostel,
        }

    @staticmethod
    def _extract_area_keywords(notes: str) -> list[str]:
        text = str(notes or "")
        candidates: list[str] = []
        patterns = [
            r"(?:住在|想住|想订|酒店在|入住|靠近|临近)([^\s，。；、,]{2,16})",
            r"([^\s，。；、,]{2,16})(?:附近|商圈|景区|地铁站|机场|火车站)",
        ]
        for pattern in patterns:
            for match in re.findall(pattern, text):
                keyword = str(match).strip(" ，。；、,")
                if 2 <= len(keyword) <= 16 and keyword not in candidates:
                    candidates.append(keyword)
        return candidates[:3]

    @staticmethod
    def _resolve_area_anchor(city: str, area_keywords: list[str]) -> dict[str, object]:
        if not area_keywords:
            return {}
        for keyword in area_keywords[:2]:
            try:
                places = search_places(query=keyword, city=city, limit=1)
            except Exception:
                continue
            if places:
                place = places[0]
                if place.get("latitude") is not None and place.get("longitude") is not None:
                    return {
                        "name": place.get("name", keyword),
                        "district": place.get("adname", ""),
                        "latitude": place.get("latitude"),
                        "longitude": place.get("longitude"),
                    }
        return {}

    @classmethod
    def _merge_hotels(cls, batches: list[object]) -> list[Hotel]:
        merged: list[Hotel] = []
        seen: set[str] = set()
        for batch in batches:
            if isinstance(batch, Exception):
                continue
            for hotel in batch:
                key = hotel.detail_url or f"{hotel.name}|{hotel.address}"
                if key in seen:
                    continue
                seen.add(key)
                merged.append(hotel)
        return merged

    @classmethod
    def _enrich_hotels(cls, hotels: list[Hotel], city: str, preference_profile: dict[str, object]) -> list[Hotel]:
        if not hotels:
            return hotels

        city_anchor = cls._resolve_city_anchor(city)
        enriched: list[Hotel] = []
        for hotel in hotels:
            update: dict[str, object] = {}
            latitude = hotel.latitude
            longitude = hotel.longitude
            district = hotel.district
            address = hotel.address

            if (latitude is None or longitude is None) and address:
                try:
                    geo = geocode_address(address=address, city=city)
                except Exception:
                    geo = {}
                latitude = geo.get("latitude", latitude)
                longitude = geo.get("longitude", longitude)
                address = str(geo.get("formatted_address") or address)
                district = str(geo.get("district") or district)

            if latitude is not None and longitude is not None:
                try:
                    reverse = reverse_geocode(float(latitude), float(longitude))
                except Exception:
                    reverse = {}
                district = str(reverse.get("district") or district)
                if not address:
                    address = str(reverse.get("formatted_address") or address)

            update["latitude"] = latitude
            update["longitude"] = longitude
            update["district"] = district
            update["address"] = address

            if city_anchor and latitude is not None and longitude is not None:
                update["distance_to_center_km"] = round(
                    cls._distance_km(
                        float(latitude),
                        float(longitude),
                        float(city_anchor["latitude"]),
                        float(city_anchor["longitude"]),
                    ),
                    1,
                )

            candidate = hotel.model_copy(update=update)
            if cls._hotel_matches_city(candidate, city, city_anchor):
                enriched.append(candidate)

        if city_anchor is not None:
            return enriched
        return enriched or hotels

    @staticmethod
    def _resolve_city_anchor(city: str) -> dict[str, float] | None:
        try:
            geo = geocode_address(address=f"{city}市中心", city=city)
        except Exception:
            return None
        if geo.get("latitude") is None or geo.get("longitude") is None:
            return None
        return {"latitude": float(geo["latitude"]), "longitude": float(geo["longitude"])}

    @classmethod
    def _hotel_matches_city(cls, hotel: Hotel, city: str, city_anchor: dict[str, float] | None) -> bool:
        city_name = city.removesuffix("市")
        city_text = "".join([hotel.address, hotel.district]).replace("市", "")
        if city_name and city_name in city_text:
            return True
        if city_anchor and hotel.latitude is not None and hotel.longitude is not None:
            return cls._distance_km(
                float(hotel.latitude),
                float(hotel.longitude),
                float(city_anchor["latitude"]),
                float(city_anchor["longitude"]),
            ) <= 60
        return True

    @classmethod
    def _best_hotel(
        cls,
        hotels: list[Hotel],
        nightly_budget: float,
        style: str,
        preference_profile: dict[str, object],
    ) -> Hotel | None:
        if not hotels:
            return None

        target_star = {
            "budget": 2.5,
            "comfort": 4.0,
            "luxury": 4.7,
            "adventure": 3.0,
            "cultural": 4.0,
            "relaxation": 4.3,
        }.get(style, 4.0)

        def score(hotel: Hotel) -> float:
            score_value = 0.0
            score_value += cls._price_band_score(hotel.price_per_night, nightly_budget, style)
            score_value += max(0.0, 18.0 - abs(hotel.star_rating - target_star) * 7.0)
            score_value += max(0.0, (hotel.user_rating - 7.0) * 2.8)
            score_value += cls._brand_score(hotel, preference_profile)
            score_value += cls._location_score(hotel, preference_profile)
            score_value += 4.0 if hotel.provider != "mock" else 0.0
            if preference_profile.get("avoid_hostel") and cls._looks_like_hostel(hotel):
                score_value -= 18.0
            if style in {"comfort", "luxury", "relaxation"} and hotel.price_per_night < nightly_budget * 0.4:
                score_value -= 8.0
            return score_value

        return max(hotels, key=score)

    @staticmethod
    def _price_band_score(price_per_night: float, nightly_budget: float, style: str) -> float:
        if nightly_budget <= 0:
            return 0.0

        lower = nightly_budget * (0.55 if style == "budget" else 0.7)
        upper = nightly_budget * 1.15
        if lower <= price_per_night <= upper:
            return 24.0
        if price_per_night < lower:
            gap = (lower - price_per_night) / max(lower, 1.0)
            return 14.0 - gap * 10.0

        gap = (price_per_night - upper) / max(upper, 1.0)
        return max(-14.0, 8.0 - gap * 18.0)

    @staticmethod
    def _brand_score(hotel: Hotel, preference_profile: dict[str, object]) -> float:
        brands = [str(item) for item in preference_profile.get("brands", [])]
        if not brands:
            return 0.0
        combined = " ".join([hotel.name, hotel.brand_name, hotel.address]).lower()
        return 18.0 if any(brand in combined for brand in brands) else -10.0

    @classmethod
    def _location_score(cls, hotel: Hotel, preference_profile: dict[str, object]) -> float:
        score_value = 0.0
        combined = " ".join([hotel.name, hotel.address, hotel.district]).lower()

        for keyword in preference_profile.get("area_keywords", []):
            if str(keyword).lower() in combined:
                score_value += 10.0

        area_anchor = preference_profile.get("area_anchor") or {}
        if area_anchor and hotel.latitude is not None and hotel.longitude is not None:
            distance = cls._distance_km(
                float(hotel.latitude),
                float(hotel.longitude),
                float(area_anchor["latitude"]),
                float(area_anchor["longitude"]),
            )
            score_value += max(-6.0, 14.0 - distance * 2.2)
            if area_anchor.get("district") and hotel.district == area_anchor.get("district"):
                score_value += 5.0

        if preference_profile.get("prefer_center"):
            score_value += max(0.0, 8.0 - hotel.distance_to_center_km * 1.2)
        if preference_profile.get("prefer_subway") and any(keyword in combined for keyword in SUBWAY_KEYWORDS):
            score_value += 4.0
        if preference_profile.get("prefer_airport") and any(keyword in combined for keyword in AIRPORT_KEYWORDS):
            score_value += 6.0
        if preference_profile.get("prefer_station") and any(keyword in combined for keyword in STATION_KEYWORDS):
            score_value += 6.0

        return score_value

    @staticmethod
    def _looks_like_hostel(hotel: Hotel) -> bool:
        combined = " ".join([hotel.name, hotel.brand_name, hotel.address]).lower()
        return any(keyword in combined for keyword in HOSTEL_KEYWORDS)

    @staticmethod
    def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        radius = 6371.0
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)

        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
        return radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
