from __future__ import annotations


def estimate_budget(
    budget_total: float | None,
    people_count: int,
    days: int | None,
    nights: int | None,
    flight_state: dict,
    hotel_state: dict,
    itinerary_state: dict,
) -> dict:
    days = days or 3
    nights = nights if nights is not None else max(days - 1, 1)
    people_count = max(people_count, 1)
    flight = float(flight_state.get("selected_total_price") or 0)
    hotel = float(hotel_state.get("selected_total_price") or hotel_state.get("estimated_total_price") or 0)
    tickets = _cost_or_default(itinerary_state, "estimated_ticket_cost", days * people_count * 80)
    local_transport = _cost_or_default(itinerary_state, "estimated_local_transport_cost", days * people_count * 45)
    food = _cost_or_default(itinerary_state, "estimated_food_cost", days * people_count * 120)
    total = flight + hotel + tickets + local_transport + food
    budget = float(budget_total or 0)
    status = "unknown_budget" if budget <= 0 else ("within_budget" if total <= budget else "over_budget")
    return {
        "budget_total": budget_total,
        "estimated_total": round(total, 2),
        "status": status,
        "breakdown": {
            "flight": round(flight, 2),
            "hotel": round(hotel, 2),
            "tickets": round(tickets, 2),
            "local_transport": round(local_transport, 2),
            "food": round(food, 2),
            "buffer": round((budget - total), 2) if budget else None,
        },
    }


def _cost_or_default(source: dict, key: str, default: float) -> float:
    value = source.get(key)
    if value in (None, ""):
        return float(default)
    return float(value)
