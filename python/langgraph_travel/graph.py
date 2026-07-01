from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langgraph_travel.agents import ContextParser, CriticAgent, FlightAgent, HotelAgent, ItineraryAgent
from langgraph_travel.plan_assembler import PlanAssembler
from langgraph_travel.revision_router import RevisionRouter
from langgraph_travel.schemas import TravelPlanState
from langgraph_travel.state import ContextBuilder, StateManager

try:
    from langgraph.graph import END, START, StateGraph
except Exception:  # pragma: no cover - local fallback for environments before dependency install.
    END = "__end__"
    START = "__start__"
    StateGraph = None


AGENT_ORDER = ["flight", "hotel", "itinerary"]


class LangGraphTravelAgent:
    def __init__(self) -> None:
        self.parser = ContextParser()
        self.manager = StateManager()
        self.context_builder = ContextBuilder()
        self.plan_assembler = PlanAssembler()
        self.revision_router = RevisionRouter()
        self.agents = {
            "flight": FlightAgent(),
            "hotel": HotelAgent(),
            "itinerary": ItineraryAgent(),
            "critic": CriticAgent(),
        }
        self.graph = self._compile_graph()

    def run(
        self,
        message: str = "",
        structured: dict[str, Any] | None = None,
        existing_state: TravelPlanState | None = None,
    ) -> TravelPlanState:
        state = self.manager.create_or_clone(existing_state)
        payload = {"message": message, "structured": structured or {}, "state": state}
        if self.graph is None:
            result = self._run_fallback(payload)
        else:
            result = self.graph.invoke(payload)
        return result["state"]

    def _compile_graph(self):
        if StateGraph is None:
            return None
        graph = StateGraph(dict)
        graph.add_node("context_parser", self._node_context_parser)
        graph.add_node("apply_event", self._node_apply_event)
        graph.add_node("route_affected_agents", self._node_route_affected_agents)
        graph.add_node("review_proposals", self._node_review_proposals)
        graph.add_node("assemble_plan", self._node_assemble_plan)
        graph.add_node("critic_agent", self._node_critic_agent)
        graph.add_node("final_response", self._node_final_response)

        graph.add_edge(START, "context_parser")
        graph.add_edge("context_parser", "apply_event")
        graph.add_edge("apply_event", "route_affected_agents")
        graph.add_edge("route_affected_agents", "review_proposals")
        graph.add_edge("review_proposals", "assemble_plan")
        graph.add_edge("assemble_plan", "critic_agent")
        graph.add_conditional_edges(
            "critic_agent",
            self._should_revise,
            {"revise": "route_affected_agents", "finish": "final_response"},
        )
        graph.add_edge("final_response", END)
        return graph.compile()

    def _run_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = self._node_context_parser(payload)
        payload = self._node_apply_event(payload)
        payload = self._node_route_affected_agents(payload)
        payload = self._node_review_proposals(payload)
        payload = self._node_assemble_plan(payload)
        payload = self._node_critic_agent(payload)
        while self._should_revise(payload) == "revise":
            payload = self._node_route_affected_agents(payload)
            payload = self._node_review_proposals(payload)
            payload = self._node_assemble_plan(payload)
            payload = self._node_critic_agent(payload)
        return self._node_final_response(payload)

    def _node_context_parser(self, payload: dict[str, Any]) -> dict[str, Any]:
        event = self.parser.parse(payload.get("message", ""), payload.get("structured") or {})
        state = payload["state"].model_copy(deep=True)
        state.parsed_event = event
        payload["state"] = state
        return payload

    def _node_apply_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        state: TravelPlanState = payload["state"]
        if state.parsed_event is None:
            state.parsed_event = self.parser.parse(payload.get("message", ""), payload.get("structured") or {})
        payload["state"] = self.manager.apply_event(state, state.parsed_event)
        return payload

    def _node_route_affected_agents(self, payload: dict[str, Any]) -> dict[str, Any]:
        state: TravelPlanState = payload["state"]
        for _ in range(len(AGENT_ORDER) + 1):
            agents = self._agents_to_run(state)
            if not agents:
                break
            parallel_agents = [agent for agent in ("flight", "hotel") if agent in agents]
            ran_parallel: set[str] = set()
            if len(parallel_agents) > 1:
                outputs = self._run_agents_parallel(state, parallel_agents)
                for agent_name in parallel_agents:
                    state = self.manager.write_agent_output(state, outputs[agent_name])
                    state = self.manager.apply_submitted_proposals(state)
                ran_parallel = set(parallel_agents)

            for agent_name in agents:
                if agent_name in ran_parallel:
                    continue
                context = self.context_builder.build(state, agent_name)
                output = self.agents[agent_name].run(context)
                state = self.manager.write_agent_output(state, output)
                state = self.manager.apply_submitted_proposals(state)
        payload["state"] = state
        return payload

    def _run_agents_parallel(self, state: TravelPlanState, agents: list[str]) -> dict[str, Any]:
        contexts = {agent: self.context_builder.build(state, agent) for agent in agents}
        outputs: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=len(agents)) as executor:
            futures = {
                executor.submit(self.agents[agent].run, contexts[agent]): agent
                for agent in agents
            }
            for future in as_completed(futures):
                agent = futures[future]
                outputs[agent] = future.result()
        return outputs

    def _node_review_proposals(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload["state"] = self.manager.apply_submitted_proposals(payload["state"])
        return payload

    def _node_assemble_plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        state: TravelPlanState = payload["state"].model_copy(deep=True)
        assembly = self.plan_assembler.assemble(state)
        state.active.candidate_plans = assembly["candidate_plans"]
        state.active.selected_plan = assembly["selected_plan"]
        state.active.current_plan["budget_state"] = assembly["budget_state"]
        state.active.current_plan["assembled_plan_state"] = assembly["assembled_plan_state"]
        state.touch()
        payload["state"] = state
        return payload

    def _node_critic_agent(self, payload: dict[str, Any]) -> dict[str, Any]:
        state: TravelPlanState = payload["state"]
        output = self.agents["critic"].run(self.context_builder.build(state, "critic"))
        state = self.manager.write_agent_output(state, output)
        state = self.manager.apply_submitted_proposals(state)
        state = self._create_revision_tasks_from_critic(state)
        payload["state"] = state
        return payload

    def _node_final_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        state: TravelPlanState = payload["state"].model_copy(deep=True)
        state.final_response = build_final_response(state)
        state.touch()
        payload["state"] = state
        return payload

    def _should_revise(self, payload: dict[str, Any]) -> str:
        state: TravelPlanState = payload["state"]
        critic = state.active.current_plan.get("critic_state", {}).get("critic_result", {})
        if critic.get("decision") in {"accept", "degrade", "fail"}:
            return "finish"
        runnable = [task for task in state.working.revision_tasks if task.status == "pending" and task.target_agent in self.agents]
        return "revise" if runnable else "finish"

    def _agents_to_run(self, state: TravelPlanState) -> list[str]:
        task_agents = [task.target_agent for task in state.working.revision_tasks if task.status == "pending"]
        stale_agents = [agent for agent, agent_state in state.agent_states.items() if agent_state.stale and agent in AGENT_ORDER]
        selected = list(dict.fromkeys(task_agents + stale_agents))
        if not selected and not state.active.current_plan:
            selected = list(AGENT_ORDER)
        selected = [agent for agent in AGENT_ORDER if agent in selected]
        for task in state.working.revision_tasks:
            if task.target_agent in selected:
                task.status = "running"
        return selected

    def _create_revision_tasks_from_critic(self, state: TravelPlanState) -> TravelPlanState:
        critic = state.active.current_plan.get("critic_state", {}).get("critic_result", {})
        if critic.get("decision") != "revise" or state.revision_round >= state.max_revision_rounds:
            state.working.revision_tasks = []
            state.active.pending_tasks = []
            return state
        signature = self._critic_revision_signature(critic)
        if signature and self._seen_revision_signature(state, signature):
            degraded = dict(critic)
            violations = degraded.get("violations") or []
            degraded["decision"] = "degrade"
            degraded["degradation"] = {
                "level": "best_effort",
                "reason": "同一组问题在一次修订后仍未改善，继续重试大概率只会重复消耗修订次数。",
                "failed_components": sorted({str(item.get("component") or "plan") for item in violations}),
                "messages": degraded.get("hard_violations") or [str(item.get("message") or "") for item in violations],
            }
            state.active.current_plan.setdefault("critic_state", {})["critic_result"] = degraded
            state.active.current_scores["decision"] = "degrade"
            state.working.revision_tasks = []
            state.active.pending_tasks = []
            state.touch()
            return state
        tasks = self.revision_router.route(state, critic)
        if not tasks:
            state.working.revision_tasks = []
            state.active.pending_tasks = []
            return state
        state.revision_round += 1
        if signature:
            state.working.temporary_findings.append(
                {
                    "type": "critic_revision_signature",
                    "signature": signature,
                    "revision_round": state.revision_round,
                    "targets": [task.target_agent for task in tasks],
                }
            )
        state.working.revision_tasks = tasks
        state.active.pending_tasks = list(tasks)
        self.manager.mark_stale(state, [task.target_agent for task in tasks])
        return state

    @staticmethod
    def _seen_revision_signature(state: TravelPlanState, signature: list[str]) -> bool:
        return any(
            item.get("type") == "critic_revision_signature" and item.get("signature") == signature
            for item in state.working.temporary_findings
        )

    @staticmethod
    def _critic_revision_signature(critic: dict[str, Any]) -> list[str]:
        result: list[str] = []
        for violation in critic.get("violations") or []:
            evidence = violation.get("evidence") or {}
            evidence_key = ""
            if violation.get("type") == "budget_violation":
                evidence_key = "|".join(
                    [
                        f"budget={_rounded_number(evidence.get('budget_total'))}",
                        f"estimated={_rounded_number(evidence.get('estimated_total'))}",
                    ]
                )
            elif violation.get("component") == "hotel":
                evidence_key = "|".join(
                    [
                        f"hotel={evidence.get('hotel_id') or ''}",
                        f"status={evidence.get('candidate_status') or violation.get('constraint_key') or ''}",
                    ]
                )
            elif violation.get("type") == "missing_data":
                missing = ",".join(str(item) for item in evidence.get("missing_components") or [])
                evidence_key = f"missing={missing}"
            elif violation.get("component") == "itinerary":
                evidence_key = "|".join(
                    [
                        f"day={evidence.get('day') or ''}",
                        f"time_slot={evidence.get('time_slot') or ''}",
                        f"time={evidence.get('time') or ''}",
                        f"arrival={evidence.get('arrival_time') or ''}",
                        f"return={evidence.get('return_departure_time') or ''}",
                        f"compactness={evidence.get('compactness') or ''}",
                        f"span={_rounded_number(evidence.get('max_span_km'))}",
                    ]
                )
            result.append(
                "|".join(
                    [
                        str(violation.get("type") or ""),
                        str(violation.get("component") or ""),
                        str(violation.get("constraint_key") or ""),
                        str(violation.get("suggested_agent") or ""),
                        evidence_key,
                    ]
                )
            )
        return sorted(result)


def _rounded_number(value: Any) -> str:
    try:
        return str(round(float(value), 2))
    except (TypeError, ValueError):
        return ""


def build_final_response(state: TravelPlanState) -> dict[str, Any]:
    constraints = state.active.constraints
    selected = state.active.selected_plan or {}
    plan = state.active.current_plan
    critic = plan.get("critic_state", {}).get("critic_result", {})
    flight = selected.get("flight") or {}
    hotel = selected.get("hotel") or {}
    itinerary = selected.get("itinerary") or plan.get("itinerary_state", {})
    budget = selected.get("budget") or plan.get("budget_state", {})
    warnings = [issue.message for issue in state.active.open_issues if issue.status == "open"]
    warnings.extend(critic.get("hard_violations", []))
    warnings.extend((critic.get("degradation") or {}).get("messages", []))
    warnings = [item for item in dict.fromkeys(warnings) if item]
    decision = str(critic.get("decision") or "unknown")
    degradation = _build_degradation_summary(critic)
    next_actions = _build_next_actions(decision, degradation, warnings)
    alternatives = [
        {
            "plan_id": item.get("plan_id"),
            "strategy": item.get("strategy"),
            "estimated_total": (item.get("budget") or {}).get("estimated_total"),
            "data_quality": item.get("data_quality"),
        }
        for item in state.active.candidate_plans
        if item.get("plan_id") != selected.get("plan_id")
    ][:4]
    return {
        "summary": f"{constraints.departure_city or '待定出发地'}出发，{constraints.destination_city or '待定目的地'}{constraints.days or ''}天国内游",
        "status": _response_status(decision),
        "flight": {
            "selected_candidate": flight.get("candidate_id"),
            "reason": "价格、时间和行程衔接综合较优" if flight else "机票待补充信息或待确认",
            "selected": flight,
        },
        "hotel": {
            "selected_hotel_id": hotel.get("hotel_id"),
            "status": hotel.get("candidate_status"),
            "reason": "单住宿点减少折腾，优先靠近核心活动区域。" if hotel else "酒店待确认或仅提供区域建议。",
            "selected": hotel,
        },
        "daily_plan": itinerary.get("daily_plan", []),
        "budget": budget,
        "critic": critic,
        "degradation": degradation,
        "data_quality": _response_data_quality(selected, critic),
        "alternatives": alternatives,
        "warnings": warnings,
        "next_actions": next_actions,
        "adjustable_options": ["降低酒店预算", "改成更轻松的行程", "减少付费活动", "更换住宿区域"],
    }


def _response_status(decision: str) -> str:
    if decision == "accept":
        return "ready"
    if decision == "degrade":
        return "best_effort"
    if decision == "revise":
        return "needs_revision"
    if decision == "fail":
        return "failed"
    return "unknown"


def _build_degradation_summary(critic: dict[str, Any]) -> dict[str, Any]:
    degradation = critic.get("degradation") or {}
    if not degradation:
        return {}
    return {
        "level": degradation.get("level") or "best_effort",
        "reason": degradation.get("reason") or "方案存在未完全满足的约束，当前仅能作为待复核方案。",
        "failed_components": list(degradation.get("failed_components") or []),
        "messages": [message for message in degradation.get("messages") or [] if message],
    }


def _response_data_quality(selected: dict[str, Any], critic: dict[str, Any]) -> str:
    if critic.get("decision") == "degrade":
        return "best_effort"
    if not selected:
        return "partial"
    if selected.get("missing_components"):
        return "partial"
    return str(selected.get("data_quality") or "verified")


def _build_next_actions(decision: str, degradation: dict[str, Any], warnings: list[str]) -> list[str]:
    if decision == "accept" and not warnings:
        return ["可以继续微调预算、住宿区域、行程节奏或兴趣偏好。"]
    actions: list[str] = []
    failed = set(degradation.get("failed_components") or [])
    if "flight" in failed:
        actions.append("补充或放宽出发时间、返程时间，以便重新筛选航班。")
    if "hotel" in failed:
        actions.append("放宽酒店位置、品牌、价格或装修年份约束，扩大可验证候选池。")
    if "itinerary" in failed:
        actions.append("降低每日活动密度，或调整抵达/返程当天的活动安排。")
    if "plan" in failed or decision == "degrade":
        actions.append("提高总预算、降低住宿/活动成本，或接受当前 best-effort 方案并人工复核。")
    if not actions and warnings:
        actions.append("请根据 warnings 中的风险点补充约束或确认是否接受当前方案。")
    return list(dict.fromkeys(actions))


def plan_from_request(
    request: str,
    structured: dict[str, Any] | None = None,
    existing_state: TravelPlanState | None = None,
) -> TravelPlanState:
    return LangGraphTravelAgent().run(message=request, structured=structured or {}, existing_state=existing_state)


def plan_from_preferences(preferences: Any) -> TravelPlanState:
    structured = {
        "budget": preferences.budget,
        "departure_city": preferences.departure_city,
        "preferred_destination": preferences.preferred_destination,
        "start_date": preferences.start_date,
        "end_date": preferences.end_date,
        "num_travelers": preferences.num_travelers,
        "interests": preferences.interests,
        "notes": preferences.notes,
        "request": preferences.notes,
    }
    return plan_from_request(preferences.notes, structured)
