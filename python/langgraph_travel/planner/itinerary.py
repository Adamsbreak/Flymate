from __future__ import annotations

from typing import Any

from models.schemas import Activity

from langgraph_travel.planner.feasibility import allowed_slots_for_day
from langgraph_travel.planner.retrieval import (
    SearchActivitiesFn,
    SearchPlacesFn,
    activity_key,
    retrieve_fallback_activities,
    retrieve_slot_candidates,
)
from langgraph_travel.planner.scoring import activity_limit, haversine_km, select_activity


def plan_itinerary(
    *,
    city: str,
    days: int,
    interests: list[str],
    pace: str,
    hotel_area: str | None = None,
    arrival_time: str | None = None,
    return_time: str | None = None,
    preferences: dict[str, Any] | None = None,
    interest_brief: dict[str, Any] | None = None,
    search_activities_fn: SearchActivitiesFn,
    search_places_fn: SearchPlacesFn,
) -> dict[str, Any]:
    """Build a deterministic multi-day itinerary from retrieval/scoring primitives.

    The adapter may still provide an LLM-derived ``interest_brief`` for broad POI
    search terms, but day orchestration, time-window handling, de-duplication,
    and notes belong here in the business planner.
    """
    preferences = preferences or {}
    interest_brief = interest_brief or {}
    total_days = max(int(days or 1), 1)
    requirement = preferences.get("itinerary_requirement") or {}
    must_names = [item.get("name") for item in requirement.get("must_include") or [] if isinstance(item, dict)]
    keywords = _dedupe_texts(must_names + interests + (interest_brief.get("poi_queries") or []) or ["本地美食", "热门景点"])
    area_keywords = _dedupe_texts(interest_brief.get("area_queries") or [])
    if hotel_area:
        keywords = _dedupe_texts([hotel_area] + keywords)
        area_keywords = _dedupe_texts([hotel_area] + area_keywords)

    daily_plan: list[dict[str, Any]] = []
    used_activity_keys: set[str] = set()
    for day in range(1, total_days + 1):
        allowed_slots = allowed_slots_for_day(day, total_days, arrival_time, return_time)
        slot_plan = plan_day(
            city=city,
            day=day,
            interests=keywords,
            pace=pace,
            allowed_slots=allowed_slots,
            used_activity_keys=used_activity_keys,
            area_keywords=area_keywords,
            preferences=preferences,
            search_activities_fn=search_activities_fn,
            search_places_fn=search_places_fn,
        )
        if day == 1 and arrival_time:
            slot_plan["notes"].append(f"已考虑抵达时间：{arrival_time}")
        if day == total_days and return_time:
            slot_plan["notes"].append(f"已考虑返程时间：{return_time}")
        daily_plan.append(slot_plan)

    source = "planner_rules"
    if interest_brief.get("source") == "llm":
        source = "llm_interest_amap_poi_rules"
    elif interest_brief:
        source = "amap_poi_rules"

    return {
        "daily_plan": daily_plan,
        "raw": {
            "source": source,
            "interest_brief": interest_brief,
        },
    }


def plan_day(
    *,
    city: str,
    day: int,
    interests: list[str],
    pace: str,
    allowed_slots: list[str],
    used_activity_keys: set[str],
    area_keywords: list[str] | None = None,
    preferences: dict[str, Any] | None = None,
    search_activities_fn: SearchActivitiesFn,
    search_places_fn: SearchPlacesFn,
) -> dict[str, Any]:
    preferences = preferences or {}
    area_keywords = area_keywords or []
    requirement = preferences.get("itinerary_requirement") or {}
    avoid_terms = _dedupe_texts((preferences.get("avoid") or []) + (requirement.get("avoid") or []))
    must_names = _dedupe_texts([item.get("name") for item in requirement.get("must_include") or [] if isinstance(item, dict)])
    anchors = _coordinate_anchors(preferences)
    compact_route = bool(preferences.get("compact_route"))
    max_activities = activity_limit(pace, requirement)
    activities: list[Activity] = []

    for slot in allowed_slots:
        candidates = retrieve_slot_candidates(
            city=city,
            interests=interests,
            slot=slot,
            area_keywords=area_keywords,
            used_activity_keys=used_activity_keys,
            avoid_terms=avoid_terms,
            search_activities_fn=search_activities_fn,
        )
        selected = select_activity(
            candidates,
            slot,
            interests,
            must_names,
            activities[-1] if activities else None,
            anchors,
            compact_route=compact_route,
        )
        if selected:
            used_activity_keys.add(activity_key(selected))
            activities.append(selected)
        if len(activities) >= max_activities:
            break

    if not activities and allowed_slots:
        fallback_activities = retrieve_fallback_activities(
            city=city,
            slot=allowed_slots[0],
            limit=max_activities,
            used_activity_keys=used_activity_keys,
            avoid_terms=avoid_terms,
            search_places_fn=search_places_fn,
        )
        for activity in fallback_activities:
            used_activity_keys.add(activity_key(activity))
        activities.extend(fallback_activities)

    planned_activities = activities[:max_activities]
    return {
        "day": day,
        "city": city,
        "main_area": _main_area(planned_activities, city),
        "pace": pace or "轻松",
        "activities": [activity.model_dump() for activity in planned_activities],
        "route_summary": _route_summary(planned_activities),
        "notes": [],
    }


def _dedupe_texts(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def _coordinate_anchors(preferences: dict[str, Any]) -> list[dict[str, float]]:
    anchors: list[dict[str, float]] = []
    raw_values: list[Any] = []
    for key in ["hotel_anchor", "anchor", "geo_anchor"]:
        if preferences.get(key):
            raw_values.append(preferences[key])
    raw_values.extend(preferences.get("geo_anchor_coords") or [])

    requirement = preferences.get("itinerary_requirement") or {}
    raw_values.extend(requirement.get("geo_anchor_coords") or [])

    for value in raw_values:
        if not isinstance(value, dict):
            continue
        lat = value.get("latitude", value.get("lat"))
        lng = value.get("longitude", value.get("lng"))
        if lat is None or lng is None:
            continue
        try:
            anchor = {"latitude": float(lat), "longitude": float(lng)}
        except (TypeError, ValueError):
            continue
        if anchor not in anchors:
            anchors.append(anchor)
    return anchors


def _main_area(activities: list[Activity], city: str) -> str:
    districts = [str(activity.district).strip() for activity in activities if str(activity.district).strip()]
    if districts:
        return max(districts, key=lambda district: (districts.count(district), -districts.index(district)))
    return city


def _route_summary(activities: list[Activity]) -> dict[str, Any]:
    if not activities:
        return {
            "status": "empty",
            "coordinate_coverage": 0.0,
            "total_travel_distance_km": 0.0,
            "total_travel_time_minutes": 0,
            "compactness": "unknown",
        }

    total_distance = sum(float(activity.travel_distance_km or 0) for activity in activities)
    total_minutes = sum(int(activity.travel_time_minutes or 0) for activity in activities)
    located = [activity for activity in activities if activity.latitude is not None and activity.longitude is not None]
    coverage = round(len(located) / len(activities), 2)
    center = None
    max_span_km = None
    if located:
        center = {
            "latitude": round(sum(float(activity.latitude) for activity in located) / len(located), 6),
            "longitude": round(sum(float(activity.longitude) for activity in located) / len(located), 6),
        }
    if len(located) >= 2:
        spans = []
        for index, current in enumerate(located):
            for other in located[index + 1 :]:
                spans.append(
                    haversine_km(
                        float(current.latitude),
                        float(current.longitude),
                        float(other.latitude),
                        float(other.longitude),
                    )
                )
        max_span_km = round(max(spans), 2) if spans else 0.0

    compactness = "unknown"
    if max_span_km is not None:
        if max_span_km <= 5:
            compactness = "compact"
        elif max_span_km <= 12:
            compactness = "moderate"
        else:
            compactness = "spread"

    summary: dict[str, Any] = {
        "status": "ok",
        "coordinate_coverage": coverage,
        "total_travel_distance_km": round(total_distance, 2),
        "total_travel_time_minutes": total_minutes,
        "compactness": compactness,
    }
    if center:
        summary["center"] = center
    if max_span_km is not None:
        summary["max_span_km"] = max_span_km
    return summary
