from __future__ import annotations

import asyncio
from typing import Sequence

from loguru import logger

from agents.base_agent import BaseAgent
from config.settings import settings
from models.schemas import PlanningState, TravelPlanState


class ParallelExecutor:
    def __init__(self, agents: Sequence[BaseAgent], timeout: int | None = None):
        self.agents = list(agents)
        self.timeout = timeout or settings.PARALLEL_TIMEOUT

    async def run(self, state: TravelPlanState) -> TravelPlanState:
        logger.info(f"[ParallelExecutor] running {len(self.agents)} agents in parallel")

        tasks = [
            asyncio.wait_for(agent.run(state.model_copy(deep=True)), timeout=self.timeout)
            for agent in self.agents
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        merged_state = state.model_copy(deep=True)
        merged_errors = list(merged_state.error_messages)
        highest_state = merged_state.state

        for agent, result in zip(self.agents, results):
            if isinstance(result, Exception):
                message = f"{agent.name} failed during parallel execution: {result}"
                logger.error(message)
                if message not in merged_errors:
                    merged_errors.append(message)
                continue

            highest_state = self._pick_state(highest_state, result.state)
            merged_errors.extend(message for message in result.error_messages if message not in merged_errors)

            if result.flight_result is not None:
                merged_state.flight_result = result.flight_result
            if result.hotel_result is not None:
                merged_state.hotel_result = result.hotel_result
            if result.activity_result is not None:
                merged_state.activity_result = result.activity_result
            if result.weather_forecast is not None:
                merged_state.weather_forecast = result.weather_forecast
            if result.destination_rec is not None:
                merged_state.destination_rec = result.destination_rec
            if result.preferences is not None:
                merged_state.preferences = result.preferences

        merged_state.error_messages = merged_errors
        merged_state.state = highest_state
        logger.info("[ParallelExecutor] completed")
        return merged_state

    @staticmethod
    def _pick_state(current: PlanningState, candidate: PlanningState) -> PlanningState:
        if current == PlanningState.FAILED or candidate == PlanningState.FAILED:
            return PlanningState.FAILED
        if candidate == PlanningState.ADJUSTING:
            return PlanningState.ADJUSTING
        if candidate == PlanningState.BUDGET_CHECKING and current != PlanningState.ADJUSTING:
            return candidate
        return current
