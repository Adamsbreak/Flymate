from __future__ import annotations

from datetime import datetime

from models.schemas import Flight


def score_flight(flight: Flight, max_price: float, max_duration: float, budget_share: float | None = None) -> float:
    max_price = max(max_price, 1)
    max_duration = max(max_duration, 1)
    price_score = 1 - (flight.price / max_price)
    duration_score = 1 - (flight.duration_hours / max_duration)
    stop_score = 1 - (flight.stops / 3)
    budget_bonus = 0.2 if budget_share and flight.price <= budget_share else 0.0
    live_bonus = 0.2 if flight.provider not in {"mock", "mock_fallback"} else 0.0
    return price_score * 0.35 + time_quality_score(flight) * 0.30 + duration_score * 0.20 + stop_score * 0.15 + budget_bonus + live_bonus


def rank_round_trip_flights(
    outbound: list[Flight],
    inbound: list[Flight],
    people_count: int,
    budget_total: float | None,
) -> list[dict]:
    if not outbound or not inbound:
        return []
    all_flights = outbound + inbound
    max_price = max(flight.price for flight in all_flights)
    max_duration = max(flight.duration_hours for flight in all_flights)
    budget_share = (budget_total or 0) * 0.18
    ranked_out = sorted(outbound, key=lambda item: score_flight(item, max_price, max_duration, budget_share), reverse=True)
    ranked_return = sorted(inbound, key=lambda item: score_flight(item, max_price, max_duration, budget_share), reverse=True)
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
                    score_flight(out_flight, max_price, max_duration, budget_share)
                    + score_flight(return_flight, max_price, max_duration, budget_share),
                    4,
                ),
                "pros": ["价格和时间综合较优"],
                "cons": [] if total_price <= (budget_total or total_price) else ["机票预算压力较高"],
            }
        )
    return candidates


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
