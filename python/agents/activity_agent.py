from __future__ import annotations

import asyncio
import math
import random
import re
from datetime import datetime, timedelta

from loguru import logger

from mcp_client import geocode_address, plan_route, search_activities, search_places
from models.schemas import Activity, ActivitySearchResult, DayPlan, TravelPlanState

from .base_agent import BaseAgent


INTEREST_TO_CATEGORY = {
    "美食": "food",
    "food": "food",
    "历史": "history",
    "文化": "history",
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
    "观光": "sightseeing",
    "photo": "sightseeing",
    "休闲": "relaxation",
    "spa": "relaxation",
    "relaxation": "relaxation",
}

SLOT_START_HOUR = {"morning": 9, "afternoon": 13, "evening": 18}


class ActivityAgent(BaseAgent):
    name = "ActivityAgent"

    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        pref = state.preferences
        dest = state.selected_destination
        if pref is None or dest is None:
            raise ValueError("Missing preference or destination")

        dates = self._get_travel_days(pref.start_date, pref.end_date)
        weather_map = {
            day.date: day.indoor_friendly
            for day in (state.weather_forecast.days if state.weather_forecast else [])
        }
        daily_budget = (pref.budget * 0.25) / max(len(dates), 1) / max(pref.num_travelers, 1)
        area_keywords = self._extract_area_keywords(pref.notes)
        anchor = await asyncio.to_thread(self._resolve_primary_anchor, state, dest.city, area_keywords)
        day_constraints = self._build_day_constraints(dates, state)

        if anchor.get("source") == "city_center":
            message = f"已自动降级为围绕 {dest.city} 市中心聚类安排行程。"
            if message not in state.error_messages:
                state.error_messages.append(message)

        day_plans = await asyncio.to_thread(
            self._build_day_plans,
            city=dest.city,
            dates=dates,
            daily_budget=daily_budget,
            interests=pref.interests,
            weather_map=weather_map,
            primary_anchor=anchor,
            area_keywords=area_keywords,
            day_constraints=day_constraints,
        )

        total_cost = 0.0
        for plan in day_plans:
            plan.day_cost = sum(activity.price for activity in plan.activities) * pref.num_travelers
            total_cost += plan.day_cost

        if not any(plan.activities for plan in day_plans):
            message = "No reliable POI itinerary could be produced from the current real-time data."
            if message not in state.error_messages:
                state.error_messages.append(message)

        state.activity_result = ActivitySearchResult(day_plans=day_plans, total_activity_cost=total_cost)
        logger.info(f"[{self.name}] planned {len(day_plans)} days, total: {total_cost:.0f}")
        return state

    @staticmethod
    def _get_travel_days(start: str, end: str) -> list[str]:
        try:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            days_count = max((end_dt - start_dt).days, 1)
            return [(start_dt + timedelta(days=index)).strftime("%Y-%m-%d") for index in range(days_count)]
        except (ValueError, TypeError):
            return ["2026-01-01"]

    @classmethod
    def _build_day_constraints(cls, dates: list[str], state: TravelPlanState) -> dict[str, dict[str, object]]:
        constraints: dict[str, dict[str, object]] = {
            date: {"slots": ["morning", "afternoon", "evening"], "note": ""} for date in dates
        }
        flight_result = state.flight_result
        outbound = flight_result.recommended_outbound if flight_result else None
        inbound = flight_result.recommended_return if flight_result else None

        arrival_dt = cls._parse_datetime(getattr(outbound, "arrival_time", ""))
        departure_dt = cls._parse_datetime(getattr(inbound, "departure_time", ""))

        if arrival_dt:
            arrival_day = arrival_dt.strftime("%Y-%m-%d")
            available_from = arrival_dt + timedelta(hours=2.5)
            allowed = [
                slot
                for slot, hour in SLOT_START_HOUR.items()
                if available_from.hour + available_from.minute / 60 <= hour
            ]
            for date in dates:
                if date < arrival_day:
                    constraints[date] = {"slots": [], "note": "航班尚未抵达，当天不安排活动。"}
                elif date == arrival_day:
                    if allowed:
                        constraints[date] = {
                            "slots": allowed,
                            "note": f"按去程航班抵达时间联动，{arrival_day} 仅安排可赶上的时段。",
                        }
                    else:
                        constraints[date] = {"slots": [], "note": "抵达较晚，当天建议休整，不安排活动。"}

        if departure_dt:
            departure_day = departure_dt.strftime("%Y-%m-%d")
            latest_end = departure_dt - timedelta(hours=3)
            allowed = [
                slot
                for slot, hour in SLOT_START_HOUR.items()
                if datetime.combine(latest_end.date(), datetime.min.time()).replace(hour=hour) <= latest_end
            ]
            for date in dates:
                if date > departure_day:
                    constraints[date] = {"slots": [], "note": "返程航班已离开，后续日期不再安排活动。"}
                elif date == departure_day:
                    if allowed:
                        constraints[date] = {
                            "slots": allowed,
                            "note": f"按返程航班起飞时间联动，{departure_day} 仅安排离港前可完成的时段。",
                        }
                    else:
                        constraints[date] = {"slots": [], "note": "返程较早，当天建议直接前往机场。"}

        return constraints

    @classmethod
    def _build_day_plans(
        cls,
        city: str,
        dates: list[str],
        daily_budget: float,
        interests: list[str],
        weather_map: dict[str, bool],
        primary_anchor: dict[str, object],
        area_keywords: list[str],
        day_constraints: dict[str, dict[str, object]],
    ) -> list[DayPlan]:
        used_names: set[str] = set()
        day_plans: list[DayPlan] = []

        for date in dates:
            constraint = day_constraints.get(date, {"slots": ["morning", "afternoon", "evening"], "note": ""})
            day_plans.append(
                cls._plan_one_day(
                    city=city,
                    date=date,
                    daily_budget=daily_budget,
                    interests=interests,
                    indoor_friendly=weather_map.get(date, False),
                    used_names=used_names,
                    primary_anchor=primary_anchor,
                    area_keywords=area_keywords,
                    available_slots=list(constraint["slots"]),
                    note=str(constraint["note"] or ""),
                )
            )
        return day_plans

    @classmethod
    def _plan_one_day(
        cls,
        city: str,
        date: str,
        daily_budget: float,
        interests: list[str],
        indoor_friendly: bool,
        used_names: set[str],
        primary_anchor: dict[str, object],
        area_keywords: list[str],
        available_slots: list[str],
        note: str,
    ) -> DayPlan:
        if not available_slots:
            return DayPlan(date=date, activities=[], route_summary=note or "当天不安排活动。")

        rng = random.Random(f"{city}|{date}|{'/'.join(interests)}|{indoor_friendly}")
        preferred_categories = cls._preferred_categories(interests)
        activities: list[Activity] = []
        moving_anchor = dict(primary_anchor)
        preferred_district = str(primary_anchor.get("district") or "")

        for slot in available_slots:
            candidates = cls._collect_candidates(
                city=city,
                slot=slot,
                interests=interests,
                indoor_friendly=indoor_friendly,
                primary_anchor=primary_anchor,
                moving_anchor=moving_anchor,
                preferred_district=preferred_district,
                area_keywords=area_keywords,
            )
            if not candidates:
                continue

            ranked = sorted(
                candidates,
                key=lambda item: cls._score_activity(
                    activity=item,
                    daily_budget=daily_budget,
                    preferred_categories=preferred_categories,
                    indoor_friendly=indoor_friendly,
                    rng=rng,
                    used_names=used_names,
                    anchor=moving_anchor,
                    hotel_anchor=primary_anchor,
                    preferred_district=preferred_district,
                    slot=slot,
                ),
                reverse=True,
            )
            selected = next((item for item in ranked if item.name not in used_names), ranked[0])
            used_names.add(selected.name)
            selected.description = f"{date} {slot} - {selected.name}"
            activities.append(selected)

            if selected.latitude is not None and selected.longitude is not None:
                moving_anchor = {
                    "latitude": float(selected.latitude),
                    "longitude": float(selected.longitude),
                    "district": selected.district or preferred_district,
                    "source": "activity",
                }
            if not preferred_district and selected.district:
                preferred_district = selected.district

        route_summary = cls._apply_route_hints(activities, primary_anchor, note)
        if not activities and not route_summary:
            route_summary = "实时 POI 不足，暂时无法生成可靠的当日路线。"
        return DayPlan(date=date, activities=activities, route_summary=route_summary)

    @classmethod
    def _collect_candidates(
        cls,
        city: str,
        slot: str,
        interests: list[str],
        indoor_friendly: bool,
        primary_anchor: dict[str, object],
        moving_anchor: dict[str, object],
        preferred_district: str,
        area_keywords: list[str],
    ) -> list[Activity]:
        collected: list[Activity] = []
        seen: set[str] = set()

        search_plans = [
            {
                "anchor": moving_anchor,
                "district": preferred_district,
                "areas": area_keywords,
            },
            {
                "anchor": primary_anchor,
                "district": str(primary_anchor.get("district") or preferred_district),
                "areas": area_keywords[:1],
            },
            {
                "anchor": primary_anchor,
                "district": "",
                "areas": [],
            },
            {
                "anchor": {},
                "district": "",
                "areas": area_keywords[:1],
            },
            {
                "anchor": {},
                "district": "",
                "areas": [],
            },
        ]

        for plan in search_plans:
            try:
                batch = search_activities(
                    city=city,
                    interests=interests,
                    slot=slot,
                    indoor_friendly=indoor_friendly,
                    limit=10,
                    anchor_latitude=plan["anchor"].get("latitude"),
                    anchor_longitude=plan["anchor"].get("longitude"),
                    preferred_district=str(plan["district"] or ""),
                    area_keywords=list(plan["areas"]),
                )
            except Exception:
                batch = []
            for item in batch:
                key = f"{item.name}|{item.address}"
                if key in seen:
                    continue
                seen.add(key)
                collected.append(item)
            if len(collected) >= 8:
                break

        return collected[:8]

    @staticmethod
    def _preferred_categories(interests: list[str]) -> set[str]:
        categories: set[str] = set()
        for interest in interests:
            normalized = str(interest).strip().lower()
            if normalized in INTEREST_TO_CATEGORY:
                categories.add(INTEREST_TO_CATEGORY[normalized])
            elif str(interest).strip() in INTEREST_TO_CATEGORY:
                categories.add(INTEREST_TO_CATEGORY[str(interest).strip()])
        return categories

    @classmethod
    def _score_activity(
        cls,
        activity: Activity,
        daily_budget: float,
        preferred_categories: set[str],
        indoor_friendly: bool,
        rng: random.Random,
        used_names: set[str],
        anchor: dict[str, object],
        hotel_anchor: dict[str, object],
        preferred_district: str,
        slot: str,
    ) -> float:
        score_value = activity.rating
        score_value += 2.6 if activity.category in preferred_categories else 0.0
        score_value += 1.2 if activity.price <= daily_budget else -1.0
        score_value += 2.5 if indoor_friendly and activity.category in {"history", "art", "shopping", "relaxation", "food"} else 0.0
        score_value -= 2.2 if indoor_friendly and activity.category in {"nature", "sightseeing"} else 0.0
        score_value += 0.8 if not indoor_friendly and activity.category in {"nature", "sightseeing"} else 0.0
        score_value -= 3.0 if activity.name in used_names else 0.0
        score_value += 1.0 if activity.provider != "mock" else 0.0

        if preferred_district and activity.district and activity.district == preferred_district:
            score_value += 4.0
        if hotel_anchor.get("district") and activity.district == hotel_anchor.get("district"):
            score_value += 2.8

        anchor_distance = cls._distance_to_anchor(activity, anchor)
        if anchor_distance is not None:
            score_value += max(-8.0, 7.0 - anchor_distance * 1.2)
        hotel_distance = cls._distance_to_anchor(activity, hotel_anchor)
        if hotel_distance is not None:
            score_value += max(-5.0, 5.0 - hotel_distance * 0.7)
            if slot == "evening":
                score_value += max(-6.0, 8.0 - hotel_distance * 1.1)

        return score_value + rng.uniform(0, 0.35)

    @staticmethod
    def _distance_to_anchor(activity: Activity, anchor: dict[str, object]) -> float | None:
        if (
            activity.latitude is None
            or activity.longitude is None
            or anchor.get("latitude") is None
            or anchor.get("longitude") is None
        ):
            return None
        return ActivityAgent._distance_km(
            float(activity.latitude),
            float(activity.longitude),
            float(anchor["latitude"]),
            float(anchor["longitude"]),
        )

    @staticmethod
    def _apply_route_hints(activities: list[Activity], primary_anchor: dict[str, object], note: str) -> str:
        if not activities:
            return note

        summary_parts: list[str] = []
        total_distance = 0.0
        total_minutes = 0

        if primary_anchor.get("latitude") is not None and primary_anchor.get("longitude") is not None:
            first_leg = ActivityAgent._route_between_anchor_and_activity(primary_anchor, activities[0])
            if first_leg:
                summary_parts.append(
                    f"{ActivityAgent._anchor_label(primary_anchor)}到首个点约 {first_leg['duration_minutes']} 分钟 / {first_leg['distance_km']:.1f} km"
                )

        if len(activities) >= 2:
            for previous, current in zip(activities, activities[1:]):
                route = ActivityAgent._route_between_activities(previous, current)
                if not route:
                    continue
                current.travel_distance_km = float(route.get("distance_km") or 0.0)
                current.travel_time_minutes = int(route.get("duration_minutes") or 0)
                total_distance += float(route.get("distance_km") or 0.0)
                total_minutes += int(route.get("duration_minutes") or 0)
            if total_minutes > 0:
                summary_parts.insert(0, f"当天点位间步行总计约 {total_minutes} 分钟 / {total_distance:.1f} km")

        if primary_anchor.get("latitude") is not None and primary_anchor.get("longitude") is not None:
            last_leg = ActivityAgent._route_between_anchor_and_activity(primary_anchor, activities[-1])
            if last_leg:
                summary_parts.append(
                    f"末点返回{ActivityAgent._anchor_label(primary_anchor)}约 {last_leg['duration_minutes']} 分钟 / {last_leg['distance_km']:.1f} km"
                )

        if note:
            summary_parts.insert(0, note)
        return "；".join(part for part in summary_parts if part)

    @staticmethod
    def _anchor_label(anchor: dict[str, object]) -> str:
        if anchor.get("source") == "city_center":
            return "市中心"
        if anchor.get("source") == "area":
            return str(anchor.get("name") or "区域锚点")
        if anchor.get("source") == "hotel":
            return "酒店"
        return "锚点"

    @staticmethod
    def _route_between_activities(previous: Activity, current: Activity) -> dict[str, object] | None:
        if None in (previous.latitude, previous.longitude, current.latitude, current.longitude):
            return None
        try:
            return plan_route(
                origin_latitude=float(previous.latitude),
                origin_longitude=float(previous.longitude),
                destination_latitude=float(current.latitude),
                destination_longitude=float(current.longitude),
            )
        except Exception:
            return None

    @staticmethod
    def _route_between_anchor_and_activity(anchor: dict[str, object], activity: Activity) -> dict[str, object] | None:
        if None in (anchor.get("latitude"), anchor.get("longitude"), activity.latitude, activity.longitude):
            return None
        try:
            return plan_route(
                origin_latitude=float(anchor["latitude"]),
                origin_longitude=float(anchor["longitude"]),
                destination_latitude=float(activity.latitude),
                destination_longitude=float(activity.longitude),
            )
        except Exception:
            return None

    @classmethod
    def _resolve_primary_anchor(
        cls,
        state: TravelPlanState,
        city: str,
        area_keywords: list[str],
    ) -> dict[str, object]:
        hotel_result = state.hotel_result
        hotel = hotel_result.recommended if hotel_result else None
        if hotel is not None:
            anchor = {
                "name": hotel.name,
                "address": hotel.address,
                "district": hotel.district,
                "latitude": hotel.latitude,
                "longitude": hotel.longitude,
                "source": "hotel",
            }
            if (hotel.latitude is None or hotel.longitude is None) and hotel.address:
                try:
                    geo = geocode_address(address=hotel.address, city=city)
                except Exception:
                    geo = {}
                anchor["latitude"] = geo.get("latitude")
                anchor["longitude"] = geo.get("longitude")
                anchor["district"] = geo.get("district") or hotel.district
            if anchor.get("latitude") is not None and anchor.get("longitude") is not None:
                return anchor

        for keyword in area_keywords:
            try:
                places = search_places(query=keyword, city=city, limit=1)
            except Exception:
                places = []
            if places:
                place = places[0]
                if place.get("latitude") is not None and place.get("longitude") is not None:
                    return {
                        "name": place.get("name") or keyword,
                        "address": place.get("address") or city,
                        "district": place.get("adname") or "",
                        "latitude": place.get("latitude"),
                        "longitude": place.get("longitude"),
                        "source": "area",
                    }

        try:
            geo = geocode_address(address=f"{city}市中心", city=city)
        except Exception:
            geo = {}
        if geo.get("latitude") is not None and geo.get("longitude") is not None:
            return {
                "name": f"{city}市中心",
                "address": str(geo.get("formatted_address") or city),
                "district": str(geo.get("district") or ""),
                "latitude": geo.get("latitude"),
                "longitude": geo.get("longitude"),
                "source": "city_center",
            }

        return {"name": city, "address": city, "district": "", "source": "city_only"}

    @staticmethod
    def _extract_area_keywords(notes: str) -> list[str]:
        text = str(notes or "")
        candidates: list[str] = []
        patterns = [
            r"(?:住在|想住|靠近|临近|酒店在|行程想去)([^\s，。；、,]{2,16})",
            r"([^\s，。；、,]{2,16})(?:附近|商圈|景区|地铁站|机场|火车站)",
        ]
        for pattern in patterns:
            for match in re.findall(pattern, text):
                keyword = str(match).strip(" ，。；、,")
                if 2 <= len(keyword) <= 16 and keyword not in candidates:
                    candidates.append(keyword)
        return candidates[:3]

    @staticmethod
    def _parse_datetime(value: str) -> datetime | None:
        text = str(value or "").strip()
        if not text:
            return None
        formats = [
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%f%z",
        ]
        for fmt in formats:
            try:
                parsed = datetime.strptime(text, fmt)
                if parsed.tzinfo is not None:
                    return parsed.replace(tzinfo=None)
                return parsed
            except ValueError:
                continue
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                return parsed.replace(tzinfo=None)
            return parsed
        except ValueError:
            return None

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
