from __future__ import annotations

from copy import deepcopy
from datetime import date
from typing import Any
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from langgraph_travel.preferences import (
    PreferenceRecord,
    PreferenceService,
    PreferenceSnapshot,
    TurnInterpreter,
)
from langgraph_travel.preferences.interpreter import merge_interpretation
from langgraph_travel.state.contracts import OrchestrationState, RequirementConflict
from langgraph_travel.state.invalidation import infer_affected_domains
from langgraph_travel.state.reducers import merge_mapping


VALID_INTENTS = {"query", "full_plan", "revise", "clarify"}
VALID_STRATEGIES = {"poi_first", "flight_first"}


def parse_intent(
    state: OrchestrationState,
    interpreter: TurnInterpreter | None = None,
) -> dict[str, Any]:
    request = deepcopy(state["request"])
    supplied = request.get("structured") or {}
    if interpreter is not None:
        try:
            interpreted = interpreter.interpret(
                request.get("raw_input", ""),
                supplied,
            )
            structured = merge_interpretation(interpreted, supplied)
            request["structured"] = structured
        except Exception:
            structured = supplied
    else:
        structured = supplied
    explicit = structured.get("intent")
    message = request.get("raw_input", "").strip()
    current_plan = state.get("plan") or {}

    if explicit in VALID_INTENTS:
        intent = explicit
        confidence = 1.0
    elif any(token in message for token in ("重新规划", "重新制定", "从头规划", "new plan")):
        intent = "full_plan"
        confidence = 0.95
    elif any(token in message for token in ("修改", "调整", "换成", "改成", "不要", "增加", "减少", "revise", "change")):
        intent = "revise"
        confidence = 0.9
    elif any(token in message for token in ("?", "？", "查询", "查看", "多少", "哪个", "哪家", "是什么")):
        intent = "query"
        confidence = 0.85
    elif current_plan.get("status") == "ready":
        intent = "revise"
        confidence = 0.65
    else:
        intent = "full_plan"
        confidence = 0.8

    request["intent"] = intent
    request["confidence"] = confidence
    return {"request": request}


def extract_requirements(state: OrchestrationState) -> dict[str, Any]:
    structured = state["request"].get("structured") or {}
    patch = deepcopy(structured.get("requirements_patch") or {})
    for section in ("constraints", "preferences"):
        values = structured.get(section)
        if isinstance(values, dict):
            patch[section] = merge_mapping(patch.get(section, {}), values)
    supplied_evidence = structured.get("preference_evidence") or []
    return {
        "requirement_patch": patch,
        "preference_evidence_patch": [
            deepcopy(item) for item in supplied_evidence if isinstance(item, dict)
        ],
    }


def load_preference_snapshot(
    state: OrchestrationState,
    service: PreferenceService | None,
) -> dict[str, Any]:
    memory = deepcopy(state["preference_memory"])
    if service is None:
        memory.update(
            {
                "load_status": "disabled",
                "profile_version": None,
                "active_preferences": [],
                "matched_preferences": [],
                "source": "none",
                "error": None,
            }
        )
        return {"preference_memory": memory}
    try:
        snapshot = service.load_snapshot(state["meta"]["user_id"])
        memory.update(
            {
                "load_status": "loaded",
                "profile_version": snapshot.profile_version,
                "active_preferences": [
                    item.model_dump(mode="json") for item in snapshot.preferences
                ],
                "matched_preferences": [],
                "source": snapshot.source,
                "error": None,
            }
        )
    except Exception as exc:
        memory.update(
            {
                "load_status": "failed",
                "profile_version": None,
                "active_preferences": [],
                "matched_preferences": [],
                "source": "fallback",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    return {"preference_memory": memory}


def merge_requirements(
    state: OrchestrationState,
    service: PreferenceService | None = None,
) -> dict[str, Any]:
    requirements = deepcopy(state["requirements"])
    patch = state.get("requirement_patch") or {}
    for section in ("constraints", "preferences"):
        values = patch.get(section)
        if isinstance(values, dict):
            requirements[section] = merge_mapping(requirements[section], values)
    preference_memory = deepcopy(state["preference_memory"])
    if service is None:
        effective = deepcopy(requirements["preferences"])
        provenance: dict[str, Any] = {}
    else:
        snapshot = PreferenceSnapshot(
            user_id=state["meta"]["user_id"],
            profile_version=preference_memory.get("profile_version") or 0,
            preferences=[
                PreferenceRecord.model_validate(item)
                for item in preference_memory["active_preferences"]
            ],
            source=preference_memory["source"],
        )
        matched = service.match(
            snapshot,
            state["request"].get("structured", {}).get("trip_context") or {},
        )
        preference_memory["matched_preferences"] = matched
        effective, provenance = service.resolve(
            requirements["preferences"],
            matched,
        )
    requirements["effective_preferences"] = effective
    requirements["preference_provenance"] = provenance
    version = state["preference_memory"].get("profile_version")
    requirements["preference_snapshot_version"] = str(version) if version is not None else None
    requirements["conflicts"] = []
    preference_memory["evidence_to_record"] = deepcopy(
        state.get("preference_evidence_patch") or []
    )
    request = deepcopy(state["request"])
    request["change_patch"] = deepcopy(patch)
    return {
        "requirements": requirements,
        "request": request,
        "preference_memory": preference_memory,
    }


def _conflict(fields: list[str], message: str) -> RequirementConflict:
    return {
        "conflict_id": f"conflict_{uuid4().hex[:10]}",
        "severity": "hard",
        "fields": fields,
        "message": message,
        "alternatives": [],
        "status": "open",
    }


def validate_requirements(state: OrchestrationState) -> dict[str, Any]:
    requirements = deepcopy(state["requirements"])
    constraints = requirements["constraints"]
    conflicts: list[RequirementConflict] = []

    budget = constraints.get("budget_total")
    if isinstance(budget, (int, float)) and budget < 0:
        conflicts.append(_conflict(["budget_total"], "总预算不能为负数"))

    start = constraints.get("start_date")
    end = constraints.get("end_date")
    if start and end:
        try:
            if date.fromisoformat(str(start)[:10]) > date.fromisoformat(str(end)[:10]):
                conflicts.append(_conflict(["start_date", "end_date"], "出发日期不能晚于结束日期"))
        except ValueError:
            conflicts.append(_conflict(["start_date", "end_date"], "旅行日期格式无法识别"))

    supplied = state["request"].get("structured", {}).get("conflicts") or []
    conflicts.extend(deepcopy(supplied))
    requirements["conflicts"] = conflicts
    return {"requirements": requirements}


def build_execution_plan(state: OrchestrationState) -> dict[str, Any]:
    request = deepcopy(state["request"])
    requirements = state["requirements"]
    control = deepcopy(state["control"])
    structured = request.get("structured") or {}
    intent = request["intent"]
    hard_conflicts = [item for item in requirements["conflicts"] if item["severity"] == "hard" and item["status"] == "open"]

    if hard_conflicts:
        intent = "clarify"
        strategy = None
        affected: list[str] = []
        steps = ["ask_user"]
        route = "clarify"
        reason = "存在未解决的硬约束冲突"
    elif intent == "query":
        strategy = None
        affected = []
        steps = ["query_answer"]
        route = "query"
        reason = "只读问题不触发业务 Agent"
    elif intent == "revise":
        strategy = control.get("strategy")
        affected = infer_affected_domains(request.get("change_patch") or {})
        explicit_targets = structured.get("target_domains") or request.get("target_domains") or []
        affected = list(dict.fromkeys([*affected, *explicit_targets]))
        if not affected:
            intent = "query"
            steps = ["query_answer"]
            route = "query"
            reason = "未检测到会改变方案的字段"
        else:
            steps = [f"revise_{domain}" for domain in affected]
            route = "revise"
            reason = "仅重新运行受变更影响的业务领域"
    else:
        requested_strategy = structured.get("strategy")
        preferences = requirements["effective_preferences"]
        if requested_strategy in VALID_STRATEGIES:
            strategy = requested_strategy
            reason = "使用显式指定的规划策略"
        elif preferences.get("must_include") or preferences.get("interests"):
            strategy = "poi_first"
            reason = "用户有明确景点偏好，先构建景点与区域骨架"
        else:
            strategy = "flight_first"
            reason = "缺少明确景点锚点，先锁定航班时间窗口"
        affected = ["flight", "hotel", "itinerary"]
        steps = (
            ["itinerary_draft", "hotel", "flight", "itinerary_finalize"]
            if strategy == "poi_first"
            else ["flight", "itinerary_draft", "hotel", "itinerary_finalize"]
        )
        route = strategy

    request["intent"] = intent
    request["target_domains"] = affected
    execution_plan = {
        "mode": intent,
        "strategy": strategy,
        "affected_domains": affected,
        "execution_steps": steps,
        "reason": reason,
        "requires_user_input": intent == "clarify",
    }
    control.update(
        {
            "strategy": strategy or control.get("strategy"),
            "affected_domains": affected,
            "execution_plan": execution_plan,
            "phase": "orchestrated",
            "route_decision": route,
            "status": "waiting_user" if intent == "clarify" else "running",
        }
    )
    return {"request": request, "control": control}


def validate_route(state: OrchestrationState) -> dict[str, Any]:
    control = deepcopy(state["control"])
    plan = control.get("execution_plan")
    valid_routes = {"query", "clarify", "revise", "poi_first", "flight_first"}
    if plan is None or control.get("route_decision") not in valid_routes:
        control["route_decision"] = "clarify"
        control["status"] = "waiting_user"
        control["phase"] = "route_guard_failed"
    return {"control": control}


def build_orchestration_subgraph(
    *,
    preference_service: PreferenceService | None = None,
    turn_interpreter: TurnInterpreter | None = None,
):
    builder = StateGraph(OrchestrationState)
    builder.add_node(
        "parse_intent",
        lambda state: parse_intent(state, turn_interpreter),
    )
    builder.add_node("extract_requirements", extract_requirements)
    builder.add_node(
        "load_preference_snapshot",
        lambda state: load_preference_snapshot(state, preference_service),
    )
    builder.add_node(
        "merge_requirements",
        lambda state: merge_requirements(state, preference_service),
    )
    builder.add_node("validate_requirements", validate_requirements)
    builder.add_node("build_execution_plan", build_execution_plan)
    builder.add_node("validate_route", validate_route)
    builder.add_edge(START, "parse_intent")
    builder.add_edge(START, "load_preference_snapshot")
    builder.add_edge("parse_intent", "extract_requirements")
    builder.add_edge(
        ["extract_requirements", "load_preference_snapshot"],
        "merge_requirements",
    )
    builder.add_edge("merge_requirements", "validate_requirements")
    builder.add_edge("validate_requirements", "build_execution_plan")
    builder.add_edge("build_execution_plan", "validate_route")
    builder.add_edge("validate_route", END)
    return builder.compile()
