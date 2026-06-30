from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Any


SLOT_WINDOWS: dict[str, tuple[float, float]] = {
    "morning": (9.0, 12.0),
    "afternoon": (14.0, 18.0),
    "evening": (19.0, 22.0),
}
AIRPORT_BUFFER_HOURS = 2.0


def allowed_slots_for_day(
    day: int,
    total_days: int,
    arrival_time: Any = None,
    return_time: Any = None,
) -> list[str]:
    slots = list(SLOT_WINDOWS)
    if int(day or 0) == 1:
        arrival = parse_datetime(arrival_time)
        if arrival:
            arrival_hour = _hour_float(arrival)
            slots = [slot for slot in slots if SLOT_WINDOWS[slot][0] >= arrival_hour + AIRPORT_BUFFER_HOURS]
    if int(day or 0) == int(total_days or 0):
        departure = parse_datetime(return_time)
        if departure:
            departure_hour = _hour_float(departure)
            slots = [
                slot
                for slot in slots
                if SLOT_WINDOWS[slot][0] + _default_slot_duration(slot) + AIRPORT_BUFFER_HOURS <= departure_hour
            ]
    return slots


def check_time_windows(daily_plan: list[dict[str, Any]], flight_windows: dict[str, Any] | None = None) -> dict[str, Any]:
    flight_windows = flight_windows or {}
    if not daily_plan:
        return {"violations": [], "trimmed": [], "daily_plan": [], "allowed_slots_by_day": {}}

    total_days = _total_days(daily_plan)
    arrival_time = flight_windows.get("arrival_time") or flight_windows.get("outbound_arrival_time")
    return_time = flight_windows.get("return_time") or flight_windows.get("return_departure_time")
    trimmed_plan = deepcopy(daily_plan)
    violations: list[dict[str, Any]] = []
    trimmed: list[dict[str, Any]] = []
    allowed_by_day: dict[int, list[str]] = {}

    for day_plan in trimmed_plan:
        day = int(day_plan.get("day") or 0)
        allowed_slots = allowed_slots_for_day(day, total_days, arrival_time, return_time)
        allowed_by_day[day] = allowed_slots
        activities = day_plan.get("activities") or []
        kept: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        for activity in activities:
            violation = _activity_violation(day, total_days, activity, arrival_time, return_time, allowed_slots)
            if violation:
                blocked.append(activity)
                violations.append(violation)
                trimmed.append(
                    {
                        "day": day,
                        "activity": activity.get("name"),
                        "time_slot": activity.get("time_slot"),
                        "reason": violation["constraint_key"],
                    }
                )
            else:
                kept.append(activity)
        if blocked:
            day_plan["activities"] = kept
            day_plan["feasibility"] = {
                "status": "trimmed",
                "allowed_slots": allowed_slots,
                "trimmed_activities": [item.get("name") for item in blocked],
            }
        else:
            existing = dict(day_plan.get("feasibility") or {})
            existing.setdefault("status", "ok")
            existing["allowed_slots"] = allowed_slots
            day_plan["feasibility"] = existing

    return {
        "violations": violations,
        "trimmed": trimmed,
        "daily_plan": trimmed_plan,
        "allowed_slots_by_day": {str(day): slots for day, slots in allowed_by_day.items()},
    }


def parse_datetime(value: Any) -> datetime | None:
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


def slot_start_hour(slot: Any) -> float:
    return SLOT_WINDOWS.get(str(slot or "").lower(), (10.0, 12.0))[0]


def _activity_violation(
    day: int,
    total_days: int,
    activity: dict[str, Any],
    arrival_time: Any,
    return_time: Any,
    allowed_slots: list[str],
) -> dict[str, Any] | None:
    slot = str(activity.get("time_slot") or "").lower()
    if slot and slot not in allowed_slots and day in {1, total_days}:
        if day == 1 and parse_datetime(arrival_time):
            return _violation("arrival_day_time_window", "首日活动与航班抵达时间冲突，需要按抵达时间裁剪行程。", activity, arrival_time)
        if day == total_days and parse_datetime(return_time):
            return _violation("return_day_time_window", "末日活动与返程航班时间冲突，需要按返程时间裁剪行程。", activity, return_time)

    if day == 1:
        arrival = parse_datetime(arrival_time)
        if arrival and slot_start_hour(slot) < _hour_float(arrival) + AIRPORT_BUFFER_HOURS:
            return _violation("arrival_day_time_window", "首日活动与航班抵达时间冲突，需要按抵达时间裁剪行程。", activity, arrival_time)

    if day == total_days:
        departure = parse_datetime(return_time)
        if departure:
            duration = _duration(activity)
            if slot_start_hour(slot) + duration + AIRPORT_BUFFER_HOURS > _hour_float(departure):
                return _violation("return_day_time_window", "末日活动与返程航班时间冲突，需要按返程时间裁剪行程。", activity, return_time)
    return None


def _violation(constraint_key: str, message: str, activity: dict[str, Any], time_value: Any) -> dict[str, Any]:
    return {
        "type": "time_violation",
        "component": "itinerary",
        "severity": "hard",
        "affected_state": "itinerary_state",
        "suggested_agent": "ItineraryAgent",
        "constraint_key": constraint_key,
        "message": message,
        "retryable": True,
        "relaxable": False,
        "evidence": {
            "time": time_value,
            "blocked_activities": [activity.get("name")],
            "time_slot": activity.get("time_slot"),
            "duration_hours": activity.get("duration_hours"),
        },
    }


def _total_days(daily_plan: list[dict[str, Any]]) -> int:
    return max((int(day.get("day") or 0) for day in daily_plan), default=len(daily_plan)) or len(daily_plan)


def _duration(activity: dict[str, Any]) -> float:
    try:
        return float(activity.get("duration_hours") or 2.0)
    except (TypeError, ValueError):
        return 2.0


def _default_slot_duration(slot: str) -> float:
    if slot == "morning":
        return 2.0
    if slot == "afternoon":
        return 2.0
    return 2.0


def _hour_float(value: datetime) -> float:
    return value.hour + value.minute / 60
