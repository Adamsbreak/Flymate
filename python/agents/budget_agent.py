from __future__ import annotations

from loguru import logger

from models.schemas import BudgetBreakdown, Flight, Hotel, PlanningState, TravelPlanState

from .base_agent import BaseAgent


class BudgetAgent(BaseAgent):
    name = "BudgetAgent"

    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        pref = state.preferences
        if pref is None:
            raise ValueError("Missing user preferences")

        flight_cost = state.flight_result.total_flight_cost if state.flight_result else 0.0
        hotel_cost = state.hotel_result.total_hotel_cost if state.hotel_result else 0.0
        activity_cost = state.activity_result.total_activity_cost if state.activity_result else 0.0

        total = flight_cost + hotel_cost + activity_cost
        remaining = pref.budget - total
        within_budget = remaining >= 0
        over_amount = max(0.0, -remaining)

        suggestions = []
        if not within_budget:
            suggestions = self._generate_suggestions(state)

        state.budget_breakdown = BudgetBreakdown(
            flight_cost=flight_cost,
            hotel_cost=hotel_cost,
            activity_cost=activity_cost,
            total_cost=total,
            budget=pref.budget,
            remaining=remaining,
            is_within_budget=within_budget,
            over_budget_amount=over_amount,
            suggestions=suggestions,
        )

        if within_budget:
            state.state = PlanningState.COMPLETED
            logger.info(f"[{self.name}] within budget: {total:.0f}/{pref.budget:.0f}")
            return state

        if state.adjustment_round < state.max_adjustments:
            state.adjustment_round += 1
            state.state = PlanningState.ADJUSTING
            self._apply_adjustments(state)
            logger.warning(f"[{self.name}] over budget by {over_amount:.0f}, adjustment round {state.adjustment_round}")
            return state

        state.state = PlanningState.COMPLETED
        state.error_messages.append(f"当前实时机酒与活动组合仍超预算 {over_amount:.0f} 元。")
        logger.warning(f"[{self.name}] still over budget after max adjustments")
        return state

    @staticmethod
    def _generate_suggestions(state: TravelPlanState) -> list[str]:
        suggestions: list[str] = []
        if state.activity_result and any(activity.price > 0 for day in state.activity_result.day_plans for activity in day.activities):
            suggestions.append("可以减少部分付费活动或把晚间项目改成自由活动。")
        if state.hotel_result and state.hotel_result.hotels and state.hotel_result.recommended:
            cheaper_hotel = BudgetAgent._find_cheaper_hotel(state)
            if cheaper_hotel:
                suggestions.append(f"可以把酒店改成 {cheaper_hotel.name}，实时价格更低。")
        if state.flight_result and (BudgetAgent._find_cheaper_flight(state.flight_result.outbound_flights, state.flight_result.recommended_outbound) or BudgetAgent._find_cheaper_flight(state.flight_result.return_flights, state.flight_result.recommended_return)):
            suggestions.append("可以改选更便宜的航班时段或接受一次中转。")
        return suggestions

    @staticmethod
    def _apply_adjustments(state: TravelPlanState) -> None:
        if state.adjustment_round == 1:
            BudgetAgent._trim_activity_costs(state)
        elif state.adjustment_round == 2:
            BudgetAgent._switch_to_cheaper_hotel(state)
        else:
            BudgetAgent._switch_to_cheaper_flights(state)

    @staticmethod
    def _trim_activity_costs(state: TravelPlanState) -> None:
        pref = state.preferences
        if pref is None or not state.activity_result:
            return

        candidates: list[tuple[int, int, float]] = []
        for day_index, day in enumerate(state.activity_result.day_plans):
            for activity_index, activity in enumerate(day.activities):
                if activity.price > 0:
                    candidates.append((day_index, activity_index, activity.price))

        if not candidates:
            return

        day_index, activity_index, _ = max(candidates, key=lambda item: item[2])
        day = state.activity_result.day_plans[day_index]
        removed = day.activities.pop(activity_index)
        state.error_messages.append(f"为贴近预算，本轮移除了付费活动：{removed.name}。")

        for plan in state.activity_result.day_plans:
            plan.day_cost = sum(activity.price for activity in plan.activities) * pref.num_travelers
        state.activity_result.total_activity_cost = sum(plan.day_cost for plan in state.activity_result.day_plans)

    @staticmethod
    def _switch_to_cheaper_hotel(state: TravelPlanState) -> None:
        pref = state.preferences
        if pref is None or not state.hotel_result or not state.hotel_result.recommended:
            return

        cheaper = BudgetAgent._find_cheaper_hotel(state)
        if not cheaper:
            return

        room_count = max(1, (pref.num_travelers + 1) // 2)
        state.hotel_result.recommended = cheaper
        state.hotel_result.total_hotel_cost = cheaper.price_per_night * state.hotel_result.total_nights * room_count
        state.error_messages.append(f"为贴近预算，本轮酒店改为：{cheaper.name}。")

    @staticmethod
    def _switch_to_cheaper_flights(state: TravelPlanState) -> None:
        pref = state.preferences
        if pref is None or not state.flight_result:
            return

        outbound = BudgetAgent._find_cheaper_flight(
            state.flight_result.outbound_flights,
            state.flight_result.recommended_outbound,
        )
        inbound = BudgetAgent._find_cheaper_flight(
            state.flight_result.return_flights,
            state.flight_result.recommended_return,
        )

        if outbound:
            state.flight_result.recommended_outbound = outbound
            state.error_messages.append(f"为贴近预算，本轮去程改为：{outbound.airline} {outbound.flight_no}。")
        if inbound:
            state.flight_result.recommended_return = inbound
            state.error_messages.append(f"为贴近预算，本轮返程改为：{inbound.airline} {inbound.flight_no}。")

        total = 0.0
        if state.flight_result.recommended_outbound:
            total += state.flight_result.recommended_outbound.price
        if state.flight_result.recommended_return:
            total += state.flight_result.recommended_return.price
        state.flight_result.total_flight_cost = total * pref.num_travelers

    @staticmethod
    def _find_cheaper_hotel(state: TravelPlanState) -> Hotel | None:
        if not state.hotel_result or not state.hotel_result.recommended:
            return None

        current = state.hotel_result.recommended
        sorted_hotels = sorted(state.hotel_result.hotels, key=lambda hotel: hotel.price_per_night)
        for hotel in sorted_hotels:
            if hotel.name != current.name and hotel.price_per_night < current.price_per_night:
                return hotel
        return None

    @staticmethod
    def _find_cheaper_flight(flights: list[Flight], current: Flight | None) -> Flight | None:
        if not current:
            return None
        sorted_flights = sorted(flights, key=lambda flight: (flight.price, flight.stops, flight.duration_hours))
        for flight in sorted_flights:
            if flight.flight_no != current.flight_no and flight.price < current.price:
                return flight
        return None
