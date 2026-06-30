from __future__ import annotations

from typing import Any

from langgraph_travel.schemas import TravelPlanState


class ContextBuilder:
    def build(self, state: TravelPlanState, agent: str) -> dict[str, Any]:
        constraints = state.active.constraints.model_dump()
        preferences = state.active.preferences.model_dump()
        current_plan = state.active.current_plan
        task = next((item for item in state.working.revision_tasks if item.target_agent == agent), None)
        base = {"task": task.model_dump() if task else {}, "state_version": state.meta.state_version}

        if agent == "flight":
            return {
                **base,
                "constraints": {
                    key: constraints.get(key)
                    for key in ["departure_city", "destination_city", "start_date", "end_date", "people_count", "budget_total"]
                },
                "preferences": {
                    "flight_preference": preferences.get("flight_preference"),
                    "price_sensitivity": preferences.get("price_sensitivity"),
                },
            }
        if agent == "hotel":
            return {
                **base,
                "constraints": {
                    key: constraints.get(key)
                    for key in ["destination_city", "start_date", "end_date", "days", "nights", "people_count", "budget_total"]
                },
                "preferences": {
                    "hotel_preference": preferences.get("hotel_preference"),
                    "hotel_requirement": preferences.get("hotel_requirement"),
                    "price_sensitivity": preferences.get("price_sensitivity"),
                    "avoid": preferences.get("avoid"),
                },
                "itinerary_summary": current_plan.get("itinerary_state", {}),
            }
        if agent == "itinerary":
            return {
                **base,
                "constraints": {
                    key: constraints.get(key)
                    for key in ["destination_city", "start_date", "end_date", "days", "people_count", "pace"]
                },
                "preferences": {
                    "interests": preferences.get("interests"),
                    "pace": preferences.get("pace"),
                    "avoid": preferences.get("avoid"),
                    "itinerary_requirement": preferences.get("itinerary_requirement"),
                },
                "flight_summary": current_plan.get("flight_state", {}),
                "hotel_summary": current_plan.get("hotel_state", {}),
            }
        return {
            **base,
            "active": state.active.model_dump(),
            "agent_states": {key: value.model_dump() for key, value in state.agent_states.items()},
            "revision_round": state.revision_round,
            "max_revision_rounds": state.max_revision_rounds,
        }
