from __future__ import annotations

from hashlib import sha1
from math import asin, cos, radians, sin, sqrt
from typing import Any

from models.schemas import Activity


def select_activity(
    candidates: list[Activity],
    slot: str,
    interests: list[str],
    must_names: list[str],
    previous: Activity | None = None,
    anchors: list[dict[str, float]] | None = None,
    compact_route: bool = False,
) -> Activity | None:
    if not candidates:
        return None
    selected = sorted(
        candidates,
        key=lambda activity: activity_sort_key(activity, slot, interests, must_names, previous, anchors, compact_route),
    )[0]
    updates: dict[str, object] = {}
    if not selected.time_slot:
        updates["time_slot"] = slot
    if previous and _has_coordinates(previous) and _has_coordinates(selected):
        distance = round(haversine_km(float(previous.latitude), float(previous.longitude), float(selected.latitude), float(selected.longitude)), 2)
        updates["travel_distance_km"] = distance
        updates["travel_time_minutes"] = max(5, int(distance * 8))
    elif _has_coordinates(selected):
        anchor_distance = nearest_anchor_distance_km(selected, anchors or [])
        if anchor_distance is not None:
            updates["travel_distance_km"] = round(anchor_distance, 2)
            updates["travel_time_minutes"] = max(5, int(anchor_distance * 8))
    return selected.model_copy(update=updates) if updates else selected


def activity_sort_key(
    activity: Activity,
    slot: str,
    interests: list[str],
    must_names: list[str],
    previous: Activity | None = None,
    anchors: list[dict[str, float]] | None = None,
    compact_route: bool = False,
) -> tuple[float, str]:
    score = score_activity(activity, slot, interests, must_names, previous, anchors, compact_route)
    return (-round(score, 4), stable_hash(f"{activity.name}|{activity.address}|{activity.provider}"))


def score_activity(
    activity: Activity,
    slot: str,
    interests: list[str],
    must_names: list[str],
    previous: Activity | None = None,
    anchors: list[dict[str, float]] | None = None,
    compact_route: bool = False,
) -> float:
    score = 0.0
    text = activity_text(activity)
    normalized_text = normal_text(text)
    if str(activity.time_slot or slot).lower() == slot:
        score += 8.0
    score += float(activity.rating or 0) * 2.0
    normalized_name = normal_text(activity.name)
    for name in must_names:
        normalized_must = normal_text(name)
        if not normalized_must:
            continue
        if normalized_name == normalized_must:
            score += 120.0
            break
        if normalized_must in normalized_text:
            score += 80.0
            break
    for index, interest in enumerate(interests[:6]):
        if normal_text(interest) and normal_text(interest) in normalized_text:
            score += max(3.0, 12.0 - index)
    if activity.price <= 0:
        score += 4.0
    elif activity.price <= 80:
        score += 2.0
    if previous and _has_coordinates(previous) and _has_coordinates(activity):
        distance = haversine_km(float(previous.latitude), float(previous.longitude), float(activity.latitude), float(activity.longitude))
        score -= min(distance, 20.0) * (3.0 if compact_route else 1.5)
    elif _has_coordinates(activity):
        anchor_distance = nearest_anchor_distance_km(activity, anchors or [])
        if anchor_distance is not None:
            score -= min(anchor_distance, 25.0) * (2.0 if compact_route else 1.0)
    return score


def activity_limit(pace: str, requirement: dict[str, Any]) -> int:
    normalized = str(requirement.get("pace") or pace or "").lower()
    party = requirement.get("party") or {}
    if normalized in {"slow", "轻松", "悠闲"}:
        limit = 2
    elif normalized in {"packed", "紧凑", "多打卡"}:
        limit = 4
    else:
        limit = 3
    if party.get("kids") or party.get("elderly"):
        limit = max(2, limit - 1)
    return limit


def avoid_activity(activity: Activity, avoid_terms: list[str]) -> bool:
    text = normal_text(activity_text(activity))
    return any(normal_text(term) and normal_text(term) in text for term in avoid_terms)


def avoid_place(place: dict[str, Any], avoid_terms: list[str]) -> bool:
    text = normal_text(" ".join(str(place.get(key) or "") for key in ["name", "address", "adname", "type", "types"]))
    return any(normal_text(term) and normal_text(term) in text for term in avoid_terms)


def place_sort_key(place: dict[str, Any]) -> tuple[str, str]:
    return (stable_hash(f"{place.get('name')}|{place.get('address')}"), str(place.get("name") or ""))


def activity_text(activity: Activity) -> str:
    return " ".join(
        str(value or "")
        for value in [
            activity.name,
            activity.category,
            activity.location,
            activity.address,
            activity.district,
            activity.description,
            activity.provider,
        ]
    )


def stable_hash(value: str) -> str:
    return sha1(str(value).encode("utf-8")).hexdigest()


def normal_text(value: object) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    radius_km = 6371.0
    dlat = radians(lat2 - lat1)
    dlng = radians(lng2 - lng1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlng / 2) ** 2
    return 2 * radius_km * asin(sqrt(a))


def nearest_anchor_distance_km(activity: Activity, anchors: list[dict[str, float]]) -> float | None:
    if not anchors or not _has_coordinates(activity):
        return None
    distances = []
    for anchor in anchors:
        lat = anchor.get("latitude")
        lng = anchor.get("longitude")
        if lat is None or lng is None:
            continue
        distances.append(haversine_km(float(lat), float(lng), float(activity.latitude), float(activity.longitude)))
    return min(distances) if distances else None


def _has_coordinates(activity: Activity) -> bool:
    return activity.latitude is not None and activity.longitude is not None
