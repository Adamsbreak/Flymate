from __future__ import annotations

from typing import Any

from models.schemas import Activity

from langgraph_travel.planner.retrieval import (
    SearchActivitiesFn,
    SearchPlacesFn,
    activity_key,
    retrieve_fallback_activities,
    retrieve_slot_candidates,
)
from langgraph_travel.planner.scoring import activity_limit, select_activity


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
        selected = select_activity(candidates, slot, interests, must_names, activities[-1] if activities else None)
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

    return {
        "day": day,
        "city": city,
        "main_area": (activities[0].district if activities else "") or city,
        "pace": pace or "轻松",
        "activities": [activity.model_dump() for activity in activities[:max_activities]],
        "notes": [],
    }


def _dedupe_texts(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result
