from __future__ import annotations

from datetime import datetime
from typing import Any

from models.schemas import Flight


def score_flight(
    flight: Flight,
    max_price: float,
    max_duration: float,
    budget_share: float | None = None,
    preferences: dict[str, Any] | None = None,
    leg: str = "outbound",
) -> float:
    max_price = max(max_price, 1)
    max_duration = max(max_duration, 1)
    price_score = 1 - (flight.price / max_price)
    duration_score = 1 - (flight.duration_hours / max_duration)
    stop_score = 1 - (flight.stops / 3)
    budget_bonus = 0.2 if budget_share and flight.price <= budget_share else 0.0
    live_bonus = 0.2 if flight.provider not in {"mock", "mock_fallback"} else 0.0
    return (
        price_score * 0.35
        + time_quality_score(flight) * 0.30
        + duration_score * 0.20
        + stop_score * 0.15
        + budget_bonus
        + live_bonus
        + flight_preference_score(flight, preferences, leg)
    )


def rank_round_trip_flights(
    outbound: list[Flight],
    inbound: list[Flight],
    people_count: int,
    budget_total: float | None,
    preferences: dict[str, Any] | None = None,
) -> list[dict]:
    if not outbound or not inbound:
        return []
    all_flights = outbound + inbound
    max_price = max(flight.price for flight in all_flights)
    max_duration = max(flight.duration_hours for flight in all_flights)
    budget_share = (budget_total or 0) * 0.18
    ranked_out = sorted(
        outbound,
        key=lambda item: score_flight(
            item,
            max_price,
            max_duration,
            budget_share,
            preferences,
            "outbound",
        ),
        reverse=True,
    )
    ranked_return = sorted(
        inbound,
        key=lambda item: score_flight(
            item,
            max_price,
            max_duration,
            budget_share,
            preferences,
            "return",
        ),
        reverse=True,
    )
    candidates: list[dict] = []
    for idx, (out_flight, return_flight) in enumerate(zip(ranked_out[:3], ranked_return[:3]), start=1):
        total_price = (out_flight.price + return_flight.price) * people_count
        candidates.append(
            {
                "candidate_id": f"flight_{idx:03d}",
                "outbound": out_flight.model_dump(),
                "return": return_flight.model_dump(),
                "total_price": total_price,
                "score": round(
                    score_flight(
                        out_flight,
                        max_price,
                        max_duration,
                        budget_share,
                        preferences,
                        "outbound",
                    )
                    + score_flight(
                        return_flight,
                        max_price,
                        max_duration,
                        budget_share,
                        preferences,
                        "return",
                    ),
                    4,
                ),
                "pros": ["价格和时间综合较优"],
                "cons": [] if total_price <= (budget_total or total_price) else ["机票预算压力较高"],
            }
        )
    return candidates


def flight_preference_score(
    flight: Flight,
    preferences: dict[str, Any] | None,
    leg: str,
) -> float:
    requirement = (preferences or {}).get("flight_requirement") or {}
    ranking = requirement.get("ranking") or {}
    score = 0.0

    preferred_airlines = {
        _normalize_text(value)
        for value in ranking.get("preferred_airlines") or []
        if str(value).strip()
    }
    if preferred_airlines:
        airline = _normalize_text(flight.airline)
        matches_airline = any(
            preferred in airline or airline in preferred
            for preferred in preferred_airlines
        )
        score += 0.18 if matches_airline else 0.0

    if ranking.get("prefer_direct"):
        score += 0.14 if flight.stops == 0 else -0.08

    departure = _parse_datetime(flight.departure_time)
    if ranking.get("avoid_red_eye") and departure is not None:
        score += -0.20 if _is_red_eye_hour(departure.hour) else 0.04

    window_key = (
        "return_time_window" if leg == "return" else "departure_time_window"
    )
    preferred_window = str(ranking.get(window_key) or "").strip().lower()
    if preferred_window and departure is not None:
        score += 0.12 if _matches_time_window(departure.hour, preferred_window) else -0.03

    return score


def time_quality_score(flight: Flight) -> float:
    departure_dt = _parse_datetime(flight.departure_time)
    arrival_dt = _parse_datetime(flight.arrival_time)
    if departure_dt is None or arrival_dt is None:
        return 0.0
    score = 0.0
    score += 0.18 if arrival_dt.date() == departure_dt.date() else -0.18
    score += 0.08 if 7 <= departure_dt.hour <= 18 else (-0.08 if departure_dt.hour >= 23 or departure_dt.hour < 6 else 0)
    score += 0.08 if arrival_dt.hour <= 21 else (-0.12 if arrival_dt.hour >= 23 or arrival_dt.hour < 6 else 0)
    return score


def _parse_datetime(value: str) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in ["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S"]:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _normalize_text(value: object) -> str:
    return "".join(str(value or "").lower().split())


def _is_red_eye_hour(hour: int) -> bool:
    return hour >= 23 or hour < 6


def _matches_time_window(hour: int, window: str) -> bool:
    aliases = {
        "morning": (6, 12),
        "上午": (6, 12),
        "afternoon": (12, 18),
        "下午": (12, 18),
        "evening": (18, 23),
        "傍晚": (18, 23),
        "晚上": (18, 23),
        "night": (23, 30),
        "夜间": (23, 30),
    }
    start, end = aliases.get(window, (-1, -1))
    normalized_hour = hour + 24 if window in {"night", "夜间"} and hour < 6 else hour
    return start <= normalized_hour < end
