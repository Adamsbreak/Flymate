from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel

from langgraph_travel.schemas import AgentOutput, Issue, ParsedEvent, Proposal, RevisionTask, TravelPlanState


DEPENDENCY_RULES: dict[str, list[str]] = {
    "constraints.departure_city": ["flight"],
    "constraints.destination_city": ["flight", "hotel", "itinerary"],
    "constraints.start_date": ["flight", "hotel", "itinerary"],
    "constraints.end_date": ["flight", "hotel", "itinerary"],
    "constraints.days": ["itinerary"],
    "constraints.people_count": ["flight", "hotel"],
    "constraints.budget_total": ["hotel"],
    "preferences.hotel_preference": ["hotel"],
    "preferences.hotel_requirement": ["hotel"],
    "preferences.price_sensitivity": ["hotel"],
    "preferences.pace": ["itinerary", "critic"],
    "preferences.interests": ["itinerary"],
    "preferences.itinerary_requirement": ["itinerary"],
}


PROPOSAL_DEPENDENCY_RULES: dict[str, list[str]] = {
    "flight_state": ["itinerary"],
    "hotel_state": ["itinerary"],
}


class StateManager:
    def create_or_clone(self, existing_state: TravelPlanState | None = None) -> TravelPlanState:
        return existing_state.model_copy(deep=True) if existing_state else TravelPlanState()

    def apply_event(self, state: TravelPlanState, event: ParsedEvent) -> TravelPlanState:
        state = state.model_copy(deep=True)
        state.parsed_event = event
        changed_fields: list[str] = []

        for key, value in event.parsed_constraints.items():
            if value in (None, "", []):
                continue
            if hasattr(state.active.constraints, key):
                old_value = getattr(state.active.constraints, key)
                if old_value != value:
                    setattr(state.active.constraints, key, value)
                    changed_fields.append(f"constraints.{key}")

        for key, value in event.preferences.items():
            if value in (None, "", []):
                continue
            if hasattr(state.active.preferences, key):
                old_value = getattr(state.active.preferences, key)
                if old_value != value:
                    setattr(state.active.preferences, key, self._coerce_model_value(old_value, value))
                    changed_fields.append(f"preferences.{key}")

        for update in event.updates:
            field = str(update.get("field", ""))
            value = update.get("new_value")
            if not field or value in (None, ""):
                continue
            if self._set_field_if_changed(state, field, value):
                changed_fields.append(field)

        if "constraints.start_date" in changed_fields or "constraints.end_date" in changed_fields:
            self._derive_trip_length(state)
        elif state.active.constraints.days and not state.active.constraints.nights:
            state.active.constraints.nights = max(state.active.constraints.days - 1, 1)

        if changed_fields:
            state.revision_round = 0
            state.working.temporary_findings = [
                item for item in state.working.temporary_findings if item.get("type") != "critic_revision_signature"
            ]

        if not state.active.assumptions:
            state.active.assumptions.extend([
                "当前只支持中国境内旅行规划。",
                "当前只做查询、推荐和方案组织，不执行下单、出票或订房。",
            ])

        affected = self.detect_affected_agents(changed_fields, event)
        if event.event_type == "new_trip_request" and not affected:
            affected = ["flight", "hotel", "itinerary"]
        self.mark_stale(state, affected)
        state.active.pending_tasks = self.create_revision_tasks(state, affected)
        state.working.revision_tasks = list(state.active.pending_tasks)
        state.history_summary.important_user_updates.append(
            {"event_type": event.event_type, "message": event.raw_message, "changed_fields": changed_fields}
        )
        state.touch()
        return state

    def detect_affected_agents(self, changed_fields: list[str], event: ParsedEvent) -> list[str]:
        agents: list[str] = []
        include_declared_agents = event.event_type != "constraint_update" or not changed_fields
        if include_declared_agents:
            for name in event.affected_agents:
                normalized = self._normalize_agent_name(name)
                if normalized and normalized not in agents:
                    agents.append(normalized)
        for field in changed_fields:
            for agent in DEPENDENCY_RULES.get(field, []):
                if agent not in agents:
                    agents.append(agent)
        if event.event_type == "constraint_update" and changed_fields and not agents:
            agents.append("critic")
        return agents

    def mark_stale(self, state: TravelPlanState, agents: list[str]) -> None:
        for agent in agents:
            if agent in state.agent_states:
                state.agent_states[agent].stale = True
        if agents and "critic" in state.agent_states:
            state.agent_states["critic"].stale = True

    def create_revision_tasks(self, state: TravelPlanState, agents: list[str]) -> list[RevisionTask]:
        tasks: list[RevisionTask] = []
        for agent in agents:
            tasks.append(
                RevisionTask(
                    target_agent=agent,
                    input_state_version=state.meta.state_version,
                    goal=f"Run {agent} planning for the current domestic trip state.",
                )
            )
        return tasks

    def write_agent_output(self, state: TravelPlanState, output: AgentOutput) -> TravelPlanState:
        state = state.model_copy(deep=True)
        state.working.agent_outputs.append(output)
        state.working.proposals.extend(output.proposals)
        state.active.open_issues.extend(output.issues)
        agent = self._normalize_agent_name(output.agent)
        if agent and agent in state.agent_states:
            state.agent_states[agent].version += 1
            state.agent_states[agent].status = output.status
            state.agent_states[agent].summary = output.summary
            state.agent_states[agent].stale = False
        state.touch()
        return state

    def apply_submitted_proposals(self, state: TravelPlanState) -> TravelPlanState:
        state = state.model_copy(deep=True)
        submitted = [proposal for proposal in state.working.proposals if proposal.status == "submitted"]
        for proposal in submitted:
            self.apply_proposal_in_place(state, proposal)
            self.mark_stale(state, PROPOSAL_DEPENDENCY_RULES.get(proposal.target_state, []))
            proposal.status = "accepted"
            state.history_summary.accepted_decisions.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "from_agent": proposal.from_agent,
                    "target_state": proposal.target_state,
                    "proposal_type": proposal.proposal_type,
                    "state_version": state.meta.state_version,
                }
            )
        state.active.open_issues = [issue for issue in state.active.open_issues if issue.status == "open"]
        state.touch()
        return state

    def apply_proposal_in_place(self, state: TravelPlanState, proposal: Proposal) -> None:
        target = proposal.target_state
        patch = deepcopy(proposal.patch)
        if target == "candidate_plans":
            state.active.candidate_plans = list(patch.get("candidate_plans", []))
        elif target == "selected_plan":
            state.active.selected_plan = patch
        elif target in {"flight_state", "hotel_state", "itinerary_state", "budget_state", "critic_state", "assembled_plan_state"}:
            existing = dict(state.active.current_plan.get(target, {}))
            existing.update(patch)
            state.active.current_plan[target] = existing
        elif target == "current_scores":
            state.active.current_scores.update(patch)
        else:
            existing = dict(state.active.current_plan.get(target, {}))
            existing.update(patch)
            state.active.current_plan[target] = existing
        state.meta.state_version += 1

    @staticmethod
    def _set_field(state: TravelPlanState, field: str, value: Any) -> None:
        if field.startswith("constraints."):
            key = field.split(".", 1)[1]
            if hasattr(state.active.constraints, key):
                setattr(state.active.constraints, key, value)
        elif field.startswith("preferences."):
            key = field.split(".", 1)[1]
            if hasattr(state.active.preferences, key):
                old_value = getattr(state.active.preferences, key)
                setattr(state.active.preferences, key, StateManager._coerce_model_value(old_value, value))

    @staticmethod
    def _set_field_if_changed(state: TravelPlanState, field: str, value: Any) -> bool:
        if field.startswith("constraints."):
            key = field.split(".", 1)[1]
            if not hasattr(state.active.constraints, key):
                return False
            old_value = getattr(state.active.constraints, key)
            if old_value == value:
                return False
            setattr(state.active.constraints, key, value)
            return True
        if field.startswith("preferences."):
            key = field.split(".", 1)[1]
            if not hasattr(state.active.preferences, key):
                return False
            old_value = getattr(state.active.preferences, key)
            coerced = StateManager._coerce_model_value(old_value, value)
            if old_value == coerced:
                return False
            setattr(state.active.preferences, key, coerced)
            return True
        return False

    @staticmethod
    def _derive_trip_length(state: TravelPlanState) -> None:
        from datetime import datetime

        start = state.active.constraints.start_date
        end = state.active.constraints.end_date
        if not start or not end:
            return
        try:
            days = max((datetime.strptime(end, "%Y-%m-%d") - datetime.strptime(start, "%Y-%m-%d")).days + 1, 1)
        except ValueError:
            return
        state.active.constraints.days = days
        state.active.constraints.nights = max(days - 1, 1)

    @staticmethod
    def _normalize_agent_name(value: str) -> str:
        text = value.replace("Agent", "").replace("_state", "").strip().lower()
        if text == "activity":
            return "itinerary"
        return text if text in {"flight", "hotel", "itinerary", "critic"} else ""

    @staticmethod
    def _coerce_model_value(old_value: Any, value: Any) -> Any:
        if isinstance(old_value, BaseModel) and isinstance(value, dict):
            return old_value.__class__.model_validate(value)
        return value
