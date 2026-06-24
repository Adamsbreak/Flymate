from __future__ import annotations

from copy import deepcopy
from typing import Any

from langgraph_travel.scoring import estimate_budget
from langgraph_travel.schemas import TravelPlanState


class PlanAssembler:
    """Deterministic node that turns local agent outputs into plan candidates."""

    def assemble(self, state: TravelPlanState) -> dict[str, Any]:
        constraints = state.active.constraints
        plan = state.active.current_plan
        flight_state = plan.get("flight_state", {})
        hotel_state = plan.get("hotel_state", {})
        itinerary_state = plan.get("itinerary_state", {})

        flights = list(flight_state.get("candidates") or [])
        hotels = list(hotel_state.get("candidates") or [])
        itinerary = deepcopy(itinerary_state)

        specs = self._candidate_specs(flights, hotels)
        if not specs:
            specs = [("plan_default", "default", None, None)]

        candidates: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for plan_id, strategy, flight, hotel in specs:
            key = (
                strategy,
                str((flight or {}).get("candidate_id")),
                str((hotel or {}).get("hotel_id")),
            )
            if key in seen:
                continue
            seen.add(key)
            candidate = self._build_candidate(
                plan_id=plan_id,
                strategy=strategy,
                flight=flight,
                hotel=hotel,
                itinerary=itinerary,
                flight_state=flight_state,
                hotel_state=hotel_state,
                constraints=constraints.model_dump(),
            )
            candidates.append(candidate)

        selected = candidates[0] if candidates else {}
        return {
            "candidate_plans": candidates,
            "selected_plan": selected,
            "budget_state": selected.get("budget", {}),
            "assembled_plan_state": {
                "candidate_count": len(candidates),
                "selected_plan_id": selected.get("plan_id"),
                "strategies": [item.get("strategy") for item in candidates],
            },
        }

    def _candidate_specs(self, flights: list[dict], hotels: list[dict]) -> list[tuple[str, str, dict | None, dict | None]]:
        default_flight = flights[0] if flights else None
        default_hotel = hotels[0] if hotels else None
        cheapest_flight = min(flights, key=lambda item: float(item.get("total_price") or 0), default=default_flight)
        cheapest_hotel = min(
            hotels,
            key=lambda item: float((item.get("hotel") or {}).get("price_per_night") or item.get("price_per_night") or 0),
            default=default_hotel,
        )
        comfort_flight = max(flights, key=lambda item: float(item.get("score") or 0), default=default_flight)
        comfort_hotel = max(hotels, key=lambda item: float(item.get("final_score") or 0), default=default_hotel)
        return [
            ("plan_default", "default", default_flight, default_hotel),
            ("plan_cheaper", "cheaper", cheapest_flight, cheapest_hotel),
            ("plan_comfort", "comfort", comfort_flight, comfort_hotel),
            ("plan_hotel_alternative", "hotel_alternative", default_flight, hotels[1] if len(hotels) > 1 else default_hotel),
            ("plan_flight_alternative", "flight_alternative", flights[1] if len(flights) > 1 else default_flight, default_hotel),
        ]

    def _build_candidate(
        self,
        plan_id: str,
        strategy: str,
        flight: dict | None,
        hotel: dict | None,
        itinerary: dict,
        flight_state: dict,
        hotel_state: dict,
        constraints: dict[str, Any],
    ) -> dict[str, Any]:
        flight_for_budget = {"selected_total_price": (flight or {}).get("total_price") or 0}
        hotel_for_budget = {"selected_total_price": self._hotel_total_price(hotel, constraints)}
        budget = estimate_budget(
            budget_total=constraints.get("budget_total"),
            people_count=int(constraints.get("people_count") or 1),
            days=constraints.get("days"),
            nights=constraints.get("nights"),
            flight_state=flight_for_budget,
            hotel_state=hotel_for_budget,
            itinerary_state=itinerary,
        )
        missing = []
        if not flight:
            missing.append("flight")
        if not hotel:
            missing.append("hotel")
        if not itinerary.get("daily_plan"):
            missing.append("itinerary")

        provider_status = {
            "flight": self._provider_status_from_flight(flight_state),
            "hotel": (hotel_state.get("provider_result") or {}).get("status", "unknown"),
            "hotel_candidate_status": (hotel or {}).get("candidate_status", "missing" if not hotel else "unknown"),
            "itinerary": (itinerary.get("raw") or {}).get("source", "unknown"),
        }
        evidence = {
            "flight_candidate_id": (flight or {}).get("candidate_id"),
            "hotel_candidate_id": (hotel or {}).get("hotel_id"),
            "hotel_status": (hotel or {}).get("candidate_status"),
            "hotel_price": ((hotel or {}).get("hotel") or {}).get("price_per_night"),
            "hotel_distance_to_anchor_km": (hotel or {}).get("distance_to_anchor_km"),
            "budget_total": constraints.get("budget_total"),
            "estimated_total": budget.get("estimated_total"),
        }
        return {
            "plan_id": plan_id,
            "strategy": strategy,
            "flight": deepcopy(flight),
            "hotel": deepcopy(hotel),
            "itinerary": deepcopy(itinerary),
            "budget": budget,
            "provider_status": provider_status,
            "evidence": evidence,
            "missing_components": missing,
            "data_quality": "partial" if missing else self._data_quality(provider_status),
        }

    @staticmethod
    def _hotel_total_price(hotel: dict | None, constraints: dict[str, Any]) -> float:
        if not hotel:
            return 0.0
        if hotel.get("selected_total_price") is not None:
            return float(hotel.get("selected_total_price") or 0)
        hotel_data = hotel.get("hotel") or {}
        nights = int(constraints.get("nights") or max(int(constraints.get("days") or 3) - 1, 1))
        rooms = max(1, (int(constraints.get("people_count") or 1) + 1) // 2)
        return float(hotel_data.get("price_per_night") or 0) * nights * rooms

    @staticmethod
    def _provider_status_from_flight(flight_state: dict) -> str:
        provider_results = flight_state.get("provider_results") or {}
        statuses = [
            str(item.get("status") or "unknown")
            for item in provider_results.values()
            if isinstance(item, dict)
        ]
        if not statuses:
            return "unknown"
        if all(status == "ok" for status in statuses):
            return "ok"
        if any(status in {"failed", "degraded"} for status in statuses):
            return "degraded"
        return statuses[0]

    @staticmethod
    def _data_quality(provider_status: dict[str, Any]) -> str:
        values = {str(value) for value in provider_status.values()}
        if values & {"failed", "degraded", "flyai_geo_unverified", "geo_verified_price_missing", "missing"}:
            return "partial"
        return "verified"
