from __future__ import annotations

from loguru import logger

from agents import ActivityAgent, BudgetAgent, DestinationAgent, FlightAgent, HotelAgent, PreferenceAgent, WeatherAgent
from models.schemas import PlanningState, TravelPlanState, UserPreferences

from .budget_loop import BudgetLoopController
from .parallel import ParallelExecutor


class TravelPlanningPipeline:
    def __init__(self) -> None:
        self.preference_agent = PreferenceAgent()
        self.destination_agent = DestinationAgent()
        self.weather_agent = WeatherAgent()
        self.flight_agent = FlightAgent()
        self.hotel_agent = HotelAgent()
        self.activity_agent = ActivityAgent()
        self.budget_agent = BudgetAgent()

        self.parallel_executor = ParallelExecutor(
            agents=[self.flight_agent, self.hotel_agent, self.activity_agent],
        )
        self.budget_loop = BudgetLoopController(
            parallel_executor=self.parallel_executor,
            budget_agent=self.budget_agent,
        )

    async def run(self, preferences: UserPreferences) -> TravelPlanState:
        state = TravelPlanState(preferences=preferences)
        logger.info("=" * 60)
        logger.info("Travel planning pipeline started")
        logger.info("=" * 60)

        state = await self.preference_agent.run(state)
        if state.state == PlanningState.FAILED:
            return state

        state = await self.destination_agent.run(state)
        if state.state == PlanningState.FAILED:
            return state

        state = await self.weather_agent.run(state)
        if state.state == PlanningState.FAILED:
            return state

        state = await self.budget_loop.run(state)

        logger.info("=" * 60)
        logger.info(f"Pipeline completed, final state: {state.state.value}")
        if state.budget_breakdown:
            budget = state.budget_breakdown
            logger.info(f"Total cost: {budget.total_cost:.0f} / Budget: {budget.budget:.0f}")
        logger.info("=" * 60)
        return state


async def quick_plan(
    budget: float = 10000,
    departure: str = "北京",
    start: str = "2026-05-01",
    end: str = "2026-05-05",
    style: str = "comfort",
    travelers: int = 1,
) -> TravelPlanState:
    from models.schemas import TravelStyle

    preferences = UserPreferences(
        budget=budget,
        travel_style=TravelStyle(style),
        departure_city=departure,
        start_date=start,
        end_date=end,
        num_travelers=travelers,
    )
    pipeline = TravelPlanningPipeline()
    return await pipeline.run(preferences)
