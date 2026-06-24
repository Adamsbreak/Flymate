from __future__ import annotations

from typing import Any

from langgraph_travel.schemas import RevisionTask, TravelPlanState


class RevisionRouter:
    """Rule-based routing from structured violations to bounded revision tasks."""

    def route(self, state: TravelPlanState, critic_result: dict[str, Any]) -> list[RevisionTask]:
        if critic_result.get("decision") != "revise":
            return []
        tasks: list[RevisionTask] = []
        seen: set[str] = set()
        for violation in critic_result.get("violations") or []:
            if not violation.get("retryable", True):
                continue
            target = self._target_agent(violation)
            if not target or target in seen:
                continue
            seen.add(target)
            tasks.append(
                RevisionTask(
                    target_agent=target,
                    priority="high" if violation.get("severity") == "hard" else "medium",
                    input_state_version=state.meta.state_version,
                    goal=self._goal(violation),
                    constraints=[str(violation.get("message") or "")],
                    allowed_changes=self._allowed_changes(target),
                    forbidden_changes=self._forbidden_changes(target),
                )
            )
        return tasks

    @staticmethod
    def _target_agent(violation: dict[str, Any]) -> str:
        suggested = str(violation.get("suggested_agent") or "").replace("Agent", "").lower()
        if suggested in {"flight", "hotel", "itinerary"}:
            return suggested
        component = str(violation.get("component") or "").lower()
        if component in {"flight", "hotel", "itinerary"}:
            return component
        if violation.get("type") == "budget_violation":
            return "hotel"
        return ""

    @staticmethod
    def _goal(violation: dict[str, Any]) -> str:
        component = violation.get("component") or "plan"
        key = violation.get("constraint_key") or violation.get("type") or "constraint"
        return f"Revise {component} to satisfy {key}."

    @staticmethod
    def _allowed_changes(target: str) -> list[str]:
        mapping = {
            "flight": ["flight_state", "assembled_plan_state", "budget_state"],
            "hotel": ["hotel_state", "assembled_plan_state", "budget_state"],
            "itinerary": ["itinerary_state", "assembled_plan_state", "budget_state"],
        }
        return mapping.get(target, [])

    @staticmethod
    def _forbidden_changes(target: str) -> list[str]:
        mapping = {
            "flight": ["hotel_state"],
            "hotel": ["flight_state"],
            "itinerary": ["flight_state", "hotel_state"],
        }
        return mapping.get(target, [])
