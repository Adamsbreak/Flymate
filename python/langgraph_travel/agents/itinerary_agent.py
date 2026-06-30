from __future__ import annotations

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
        itinerary = self.adapter.generate_itinerary(
            destination_city=city,
            days=days,
            interests=preferences.get("interests") or ["美食", "城市漫步"],
            pace=preferences.get("pace") or constraints.get("pace") or "轻松",
            hotel_area=hotel_summary.get("recommended_area"),
            arrival_time=_flight_time(flight_summary, "outbound", "arrival_time"),
            return_time=_flight_time(flight_summary, "return", "departure_time"),
            preferences=preferences,
        )
        daily_plan = itinerary.get("daily_plan", [])
        proposal = Proposal(
            from_agent=self.name,
            target_state="itinerary_state",
            proposal_type="update_itinerary",
            patch={
                "daily_plan": daily_plan,
                "estimated_ticket_cost": days * 80 * int(constraints.get("people_count") or 1),
                "estimated_local_transport_cost": days * 45 * int(constraints.get("people_count") or 1),
                "estimated_food_cost": days * 120 * int(constraints.get("people_count") or 1),
                "raw": itinerary.get("raw", {}),
            },
            reason="围绕住宿区域、兴趣偏好和轻松节奏生成每日安排。",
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
