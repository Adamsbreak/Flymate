from __future__ import annotations

from typing import Any

from langgraph_travel.adapters import DomesticItineraryAPIAdapter
from langgraph_travel.schemas import AgentOutput, Proposal


class ItineraryAgent:
    name = "ItineraryAgent"

    def __init__(self, adapter: DomesticItineraryAPIAdapter | None = None) -> None:
        self.adapter = adapter or DomesticItineraryAPIAdapter()

    def run(self, context: dict) -> AgentOutput:
        constraints = context["constraints"]
        preferences = context.get("preferences") or {}
        city = constraints.get("destination_city") or "目的地"
        days = int(constraints.get("days") or 3)
        hotel_summary = context.get("hotel_summary") or {}
        flight_summary = context.get("flight_summary") or {}
        task = context.get("task") or {}
        itinerary_preferences = _itinerary_preferences(preferences, constraints, task)
        hotel_anchor = _hotel_anchor(hotel_summary)
        if hotel_anchor:
            itinerary_preferences["preferences"]["hotel_anchor"] = hotel_anchor
        itinerary = self.adapter.generate_itinerary(
            destination_city=city,
            days=days,
            interests=itinerary_preferences["interests"],
            pace=itinerary_preferences["pace"],
            hotel_area=hotel_summary.get("recommended_area"),
            arrival_time=_flight_time(flight_summary, "outbound", "arrival_time"),
            return_time=_flight_time(flight_summary, "return", "departure_time"),
            preferences=itinerary_preferences["preferences"],
        )
        daily_plan = itinerary.get("daily_plan", [])
        estimates = _estimate_itinerary_costs(daily_plan, int(constraints.get("people_count") or 1))
        proposal = Proposal(
            from_agent=self.name,
            target_state="itinerary_state",
            proposal_type="update_itinerary",
            patch={
                "daily_plan": daily_plan,
                "estimated_ticket_cost": estimates["tickets"],
                "estimated_local_transport_cost": estimates["local_transport"],
                "estimated_food_cost": estimates["food"],
                "cost_estimate_quality": estimates["quality"],
                "raw": itinerary.get("raw", {}),
            },
            reason="围绕住宿区域、结构化行程偏好和当前修订约束生成每日安排。",
        )
        return AgentOutput(
            agent=self.name,
            status="success" if daily_plan else "fallback",
            output_type="itinerary_plan",
            summary=f"生成 {len(daily_plan)} 天行程。",
            proposals=[proposal],
        )


def _flight_time(flight_state: dict, leg: str, key: str) -> str | None:
    candidates = flight_state.get("candidates") or []
    selected_id = flight_state.get("selected_candidate_id")
    candidate = next((item for item in candidates if item.get("candidate_id") == selected_id), candidates[0] if candidates else {})
    leg_data = candidate.get(leg) or {}
    return leg_data.get(key)


def _hotel_anchor(hotel_state: dict[str, Any]) -> dict[str, Any] | None:
    explicit = _coerce_anchor(hotel_state.get("hotel_anchor"))
    if explicit:
        return explicit

    selected_hotel = hotel_state.get("selected_hotel")
    if isinstance(selected_hotel, dict):
        anchor = _coerce_anchor(selected_hotel)
        if anchor:
            return anchor

    selected_id = hotel_state.get("selected_hotel_id")
    candidates = hotel_state.get("candidates") or []
    candidate = next((item for item in candidates if item.get("hotel_id") == selected_id), candidates[0] if candidates else {})
    hotel = candidate.get("hotel") if isinstance(candidate, dict) else None
    return _coerce_anchor(hotel if isinstance(hotel, dict) else None)


def _coerce_anchor(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if not value:
        return None
    lat = value.get("latitude", value.get("lat"))
    lng = value.get("longitude", value.get("lng"))
    if lat is None or lng is None:
        return None
    try:
        anchor = {"latitude": float(lat), "longitude": float(lng)}
    except (TypeError, ValueError):
        return None
    for key in ["name", "address", "district"]:
        if value.get(key):
            anchor[key] = value[key]
    return anchor


def _itinerary_preferences(preferences: dict[str, Any], constraints: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    requirement = preferences.get("itinerary_requirement") or {}
    environment = str(requirement.get("environment") or "").lower()
    mobility_mode = str(requirement.get("mobility_mode") or "").lower()
    walking_tolerance = str(requirement.get("walking_tolerance") or "").lower()
    interests = _dedupe_texts(
        _as_list(requirement.get("geo_anchors"))
        + [item.get("name") for item in requirement.get("must_include") or [] if isinstance(item, dict)]
        + _as_list(requirement.get("themes"))
        + _as_list(preferences.get("interests"))
    )
    if environment == "indoor":
        interests = _dedupe_texts(interests + ["室内景点", "博物馆", "美术馆"])
    elif environment == "outdoor":
        interests = _dedupe_texts(interests + ["户外景点", "公园", "自然风光"])
    if mobility_mode == "walking":
        interests = _dedupe_texts(interests + ["城市漫步"])
    if not interests:
        interests = ["美食", "城市漫步"]

    pace = _display_pace(requirement.get("pace") or preferences.get("pace") or constraints.get("pace") or "轻松")
    avoid = _dedupe_texts(_as_list(requirement.get("avoid")) + _as_list(preferences.get("avoid")))
    task_text = " ".join(
        str(value)
        for value in [
            task.get("goal"),
            " ".join(task.get("constraints") or []),
            " ".join(task.get("allowed_changes") or []),
        ]
        if value
    )
    if any(keyword in task_text for keyword in ["activity_density", "comfort_issue", "降低密度", "偏满", "时间冲突", "time_window"]):
        pace = "轻松"
        avoid = _dedupe_texts(avoid + ["太赶"])
    revision_compact_route = any(
        keyword in task_text
        for keyword in ["route_compactness", "geo_compactness", "跨度过大", "重新收拢", "同一区域", "跨区"]
    )
    compact_route = (
        revision_compact_route
        or bool(preferences.get("compact_route"))
        or mobility_mode == "walking"
        or walking_tolerance == "low"
    )
    if walking_tolerance == "low":
        pace = "轻松"
        avoid = _dedupe_texts(avoid + ["长距离步行", "跨区折返"])
    if revision_compact_route:
        pace = "轻松"
        avoid = _dedupe_texts(avoid + ["跨区折返", "长距离移动"])
    if any(keyword in task_text for keyword in ["budget_violation", "预算", "付费", "tickets"]):
        avoid = _dedupe_texts(avoid + ["付费活动", "太贵"])

    adapter_preferences = dict(preferences)
    adapter_preferences["interests"] = interests
    adapter_preferences["pace"] = pace
    adapter_preferences["avoid"] = avoid
    adapter_preferences["compact_route"] = compact_route
    if task:
        adapter_preferences["revision_task"] = {
            "goal": task.get("goal"),
            "constraints": task.get("constraints") or [],
            "allowed_changes": task.get("allowed_changes") or [],
        }
    return {"interests": interests, "pace": pace, "preferences": adapter_preferences}


def _estimate_itinerary_costs(daily_plan: list[dict[str, Any]], people_count: int) -> dict[str, Any]:
    activities = [
        activity
        for day in daily_plan
        for activity in (day.get("activities") or [])
        if isinstance(activity, dict)
    ]
    ticket_prices = [_to_float(activity.get("price")) for activity in activities if activity.get("price") not in (None, "")]
    travel_minutes = [
        _to_float(activity.get("travel_from_prev_minutes", activity.get("travel_time_minutes")))
        for activity in activities
        if activity.get("travel_from_prev_minutes", activity.get("travel_time_minutes")) not in (None, "")
    ]
    tickets = round(sum(ticket_prices) * max(people_count, 1), 2)
    local_transport, local_transport_quality = _estimate_local_transport_cost(daily_plan, travel_minutes, people_count)
    food = _estimate_food_cost(daily_plan, people_count)
    return {
        "tickets": tickets,
        "local_transport": local_transport,
        "food": food,
        "quality": {
            "tickets": "provider_price" if ticket_prices else "missing_price",
            "local_transport": local_transport_quality,
            "food": "rule_of_thumb_by_daypart" if food > 0 else "missing_food_context",
        },
    }


def _estimate_local_transport_cost(
    daily_plan: list[dict[str, Any]],
    travel_minutes: list[float],
    people_count: int,
) -> tuple[float, str]:
    people = max(people_count, 1)
    positive_minutes = [minutes for minutes in travel_minutes if minutes > 0]
    if positive_minutes:
        return round(sum(positive_minutes) * 1.5 * people, 2), "route_minutes_estimate"

    active_days = sum(1 for day in daily_plan if any(isinstance(activity, dict) for activity in (day.get("activities") or [])))
    if active_days:
        return round(active_days * people * 45.0, 2), "rule_of_thumb_by_active_day"
    return 0.0, "missing_route_context"


def _estimate_food_cost(daily_plan: list[dict[str, Any]], people_count: int) -> float:
    people = max(people_count, 1)
    total_per_person = 0.0
    for day in daily_plan:
        activities = [activity for activity in (day.get("activities") or []) if isinstance(activity, dict)]
        if not activities:
            continue
        slots = {str(activity.get("time_slot") or "").lower() for activity in activities}
        slots.discard("")
        if not slots:
            total_per_person += 120.0
            continue
        if "morning" in slots:
            total_per_person += 35.0
        if "morning" in slots or "afternoon" in slots:
            total_per_person += 45.0
        if "afternoon" in slots or "evening" in slots:
            total_per_person += 55.0
    return round(total_per_person * people, 2)


def _display_pace(value: Any) -> str:
    text = str(value or "").lower()
    if text in {"slow", "轻松", "悠闲"}:
        return "轻松"
    if text in {"packed", "紧凑", "多打卡"}:
        return "紧凑"
    return "正常"


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _dedupe_texts(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def _to_float(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
