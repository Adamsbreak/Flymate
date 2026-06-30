from __future__ import annotations

from collections.abc import Callable
from typing import Any

from models.schemas import Activity
from tools.activity_search import search_activities as default_search_activities
from tools.places_search import search_places as default_search_places

from langgraph_travel.cache import cache_key, tool_cache
from langgraph_travel.planner.scoring import avoid_activity, avoid_place, place_sort_key


SearchActivitiesFn = Callable[..., list[Activity]]
SearchPlacesFn = Callable[..., list[dict[str, Any]]]


def retrieve_slot_candidates(
    *,
    city: str,
    interests: list[str],
    slot: str,
    area_keywords: list[str] | None = None,
    used_activity_keys: set[str] | None = None,
    avoid_terms: list[str] | None = None,
    search_activities_fn: SearchActivitiesFn = default_search_activities,
) -> list[Activity]:
    area_keywords = area_keywords or []
    used_activity_keys = used_activity_keys or set()
    avoid_terms = avoid_terms or []
    candidates: list[Activity] = []
    for interest in interests[:6]:
        try:
            batch = tool_cache.get_or_set(
                cache_key("activity", city=city, interest=interest, slot=slot, areas=",".join(area_keywords[:3])),
                lambda interest=interest, slot=slot: search_activities_fn(
                    city=city,
                    interests=[interest],
                    slot=slot,
                    limit=5,
                    area_keywords=area_keywords,
                ),
            )
        except Exception:
            batch = []
        candidates.extend(
            activity
            for activity in batch
            if activity_key(activity) not in used_activity_keys and not avoid_activity(activity, avoid_terms)
        )
    return candidates


def retrieve_fallback_activities(
    *,
    city: str,
    slot: str,
    limit: int,
    used_activity_keys: set[str] | None = None,
    avoid_terms: list[str] | None = None,
    search_places_fn: SearchPlacesFn = default_search_places,
) -> list[Activity]:
    used_activity_keys = used_activity_keys or set()
    avoid_terms = avoid_terms or []
    places = tool_cache.get_or_set(
        cache_key("places", city=city, query=f"{city}热门景点", limit=5),
        lambda: search_places_fn(query=f"{city}热门景点", city=city, limit=5),
    )
    activities: list[Activity] = []
    for place in sorted(places, key=place_sort_key):
        key = f"{place.get('name')}|{place.get('address')}"
        if key in used_activity_keys or avoid_place(place, avoid_terms):
            continue
        activities.append(
            Activity(
                name=str(place.get("name") or "城市漫步"),
                category="sightseeing",
                address=str(place.get("address") or ""),
                district=str(place.get("adname") or ""),
                latitude=place.get("latitude"),
                longitude=place.get("longitude"),
                provider="amap_place_fallback",
                time_slot=slot,
            )
        )
        if len(activities) >= limit:
            break
    return activities


def activity_key(activity: Activity) -> str:
    return f"{activity.name}|{activity.address}|{activity.provider}"
