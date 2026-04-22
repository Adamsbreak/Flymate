from __future__ import annotations

import asyncio
from datetime import datetime

from loguru import logger

from mcp_client import search_flights
from models.schemas import Flight, FlightSearchResult, TravelPlanState

from .base_agent import BaseAgent


class FlightAgent(BaseAgent):
    name = "FlightAgent"

    async def execute(self, state: TravelPlanState) -> TravelPlanState:
        pref = state.preferences
        dest = state.selected_destination
        if pref is None or dest is None:
            raise ValueError("Missing preference or destination")

        outbound, returns = await asyncio.gather(
            asyncio.to_thread(
                search_flights,
                departure_city=pref.departure_city,
                arrival_city=dest.city,
                date=pref.start_date,
                cabin_class="economy",
                count=8,
                adults=pref.num_travelers,
            ),
            asyncio.to_thread(
                search_flights,
                departure_city=dest.city,
                arrival_city=pref.departure_city,
                date=pref.end_date,
                cabin_class="economy",
                count=8,
                adults=pref.num_travelers,
            ),
        )

        recommended_outbound = self._best_flight(outbound, pref.budget * 0.18)
        recommended_return = self._best_flight(returns, pref.budget * 0.18)

        total = 0.0
        if recommended_outbound:
            total += recommended_outbound.price
        if recommended_return:
            total += recommended_return.price
        total *= pref.num_travelers

        if not outbound or not returns:
            state.error_messages.append("实时航班数据暂未查到完整的往返结果。")

        state.flight_result = FlightSearchResult(
            outbound_flights=outbound,
            return_flights=returns,
            recommended_outbound=recommended_outbound,
            recommended_return=recommended_return,
            total_flight_cost=total,
        )
        logger.info(f"[{self.name}] selected flights total: {total:.0f}")
        return state

    @staticmethod
    def _best_flight(flights: list[Flight], budget_share: float) -> Flight | None:
        if not flights:
            return None

        max_price = max(flight.price for flight in flights) or 1
        max_duration = max(flight.duration_hours for flight in flights) or 1

        def score(flight: Flight) -> float:
            price_score = 1 - (flight.price / max_price)
            duration_score = 1 - (flight.duration_hours / max_duration)
            stop_score = 1 - (flight.stops / 3)
            budget_bonus = 0.2 if flight.price <= budget_share else 0.0
            live_bonus = 0.2 if flight.provider != "mock" else 0.0
            time_bonus = FlightAgent._time_quality_score(flight)
            return price_score * 0.34 + duration_score * 0.22 + stop_score * 0.16 + budget_bonus + live_bonus + time_bonus

        return max(flights, key=score)

    @staticmethod
    def _time_quality_score(flight: Flight) -> float:
        departure_dt = FlightAgent._parse_datetime(flight.departure_time)
        arrival_dt = FlightAgent._parse_datetime(flight.arrival_time)
        if departure_dt is None or arrival_dt is None:
            return 0.0

        score = 0.0
        if arrival_dt.date() == departure_dt.date():
            score += 0.18
        else:
            score -= 0.18

        if 7 <= departure_dt.hour <= 18:
            score += 0.08
        elif departure_dt.hour >= 23 or departure_dt.hour < 6:
            score -= 0.08

        if arrival_dt.hour <= 21:
            score += 0.08
        elif arrival_dt.hour >= 23 or arrival_dt.hour < 6:
            score -= 0.12

        return score

    @staticmethod
    def _parse_datetime(value: str) -> datetime | None:
        text = str(value or "").strip()
        if not text:
            return None

        formats = [
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%f%z",
        ]
        for fmt in formats:
            try:
                parsed = datetime.strptime(text, fmt)
                if parsed.tzinfo is not None:
                    return parsed.replace(tzinfo=None)
                return parsed
            except ValueError:
                continue

        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                return parsed.replace(tzinfo=None)
            return parsed
        except ValueError:
            return None
