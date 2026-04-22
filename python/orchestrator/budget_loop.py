from __future__ import annotations

from loguru import logger

from agents.budget_agent import BudgetAgent
from config.settings import settings
from models.schemas import PlanningState, TravelPlanState

from .parallel import ParallelExecutor


class BudgetLoopController:
    def __init__(
        self,
        parallel_executor: ParallelExecutor,
        budget_agent: BudgetAgent | None = None,
        max_retries: int | None = None,
    ):
        self.parallel_executor = parallel_executor
        self.budget_agent = budget_agent or BudgetAgent()
        self.max_retries = max_retries or settings.BUDGET_MAX_RETRIES

    async def run(self, state: TravelPlanState) -> TravelPlanState:
        state.max_adjustments = self.max_retries

        for attempt in range(self.max_retries + 1):
            label = "initial search" if attempt == 0 else f"adjustment round {attempt}"
            logger.info(f"[BudgetLoop] {label}")

            if attempt == 0:
                state = await self.parallel_executor.run(state)

            state.state = PlanningState.BUDGET_CHECKING
            state = await self.budget_agent.run(state)

            if state.state == PlanningState.COMPLETED:
                logger.info(f"[BudgetLoop] completed after {attempt + 1} pass(es)")
                return state

            if state.state == PlanningState.FAILED:
                logger.error("[BudgetLoop] failed")
                return state

        logger.warning(f"[BudgetLoop] max retries reached: {self.max_retries}")
        state.state = PlanningState.COMPLETED
        return state
