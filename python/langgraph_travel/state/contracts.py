from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict


Intent = Literal["query", "full_plan", "revise", "clarify"]
Strategy = Literal["poi_first", "flight_first"]
DomainStatus = Literal["empty", "pending", "running", "ready", "stale", "failed"]
ReviewDecision = Literal["pending", "accept", "revise", "clarify", "degrade", "fail"]


class RunMeta(TypedDict):
    user_id: str
    goal_id: str
    turn_id: str
    state_version: int
    plan_version: int
    created_at: str
    updated_at: str


class PendingQuestion(TypedDict):
    question_id: str
    prompt: str
    options: list[dict[str, Any]]
    reason: str


class ConversationState(TypedDict):
    recent_messages: list[dict[str, Any]]
    history_summary: str
    pending_question: PendingQuestion | None


class RequestState(TypedDict):
    raw_input: str
    structured: dict[str, Any]
    intent: Intent
    target_domains: list[str]
    change_patch: dict[str, Any]
    confidence: float


class RequirementConflict(TypedDict):
    conflict_id: str
    severity: Literal["soft", "hard"]
    fields: list[str]
    message: str
    alternatives: list[dict[str, Any]]
    status: Literal["open", "resolved"]


class RequirementState(TypedDict):
    constraints: dict[str, Any]
    preferences: dict[str, Any]
    effective_preferences: dict[str, Any]
    preference_provenance: dict[str, Any]
    assumptions: list[dict[str, Any]]
    conflicts: list[RequirementConflict]
    preference_snapshot_version: str | None


class PreferenceMemoryState(TypedDict):
    load_status: Literal["not_loaded", "loaded", "failed", "disabled"]
    profile_version: int | None
    active_preferences: list[dict[str, Any]]
    matched_preferences: list[dict[str, Any]]
    evidence_to_record: list[dict[str, Any]]
    source: Literal["redis", "postgresql", "memory", "fallback", "none"]
    error: str | None


class ExecutionPlan(TypedDict):
    mode: Intent
    strategy: Strategy | None
    affected_domains: list[str]
    execution_steps: list[str]
    reason: str
    requires_user_input: bool


class ControlState(TypedDict):
    strategy: Strategy | None
    phase: str
    affected_domains: list[str]
    completed_domains: list[str]
    execution_plan: ExecutionPlan | None
    revision_round: int
    max_revision_rounds: int
    last_revision_signature: str | None
    route_decision: str | None
    status: Literal["idle", "running", "waiting_user", "completed", "failed"]


class DomainState(TypedDict):
    status: DomainStatus
    version: int
    input_fingerprint: str | None
    dependency_versions: dict[str, int]
    candidate_refs: list[str]
    selected_id: str | None
    data: dict[str, Any]
    assumptions: list[dict[str, Any]]
    issues: list[dict[str, Any]]
    summary: str


class PlanState(TypedDict):
    status: Literal["empty", "stale", "ready", "failed"]
    version: int
    candidates: list[dict[str, Any]]
    selected: dict[str, Any]
    summary: str


class RevisionTask(TypedDict):
    task_id: str
    target_domain: str
    reason: str
    allowed_changes: list[str]
    forbidden_changes: list[str]
    status: Literal["pending", "running", "completed", "cancelled"]


class ReviewState(TypedDict):
    decision: ReviewDecision
    violations: list[dict[str, Any]]
    revision_tasks: list[RevisionTask]
    signature: str | None
    summary: str


class ResponseState(TypedDict):
    kind: Literal["query", "plan", "clarification", "error"]
    status: str
    content: str
    data: dict[str, Any]


class StateEvent(TypedDict):
    event_id: str
    type: str
    source: str
    payload: dict[str, Any]


class TravelGraphState(TypedDict):
    meta: RunMeta
    conversation: ConversationState
    request: RequestState
    requirements: RequirementState
    preference_memory: PreferenceMemoryState
    control: ControlState
    flight: DomainState
    hotel: DomainState
    itinerary: DomainState
    plan: PlanState
    review: ReviewState
    response: ResponseState | None
    events: Annotated[list[StateEvent], operator.add]


class OrchestrationState(TypedDict, total=False):
    meta: RunMeta
    conversation: ConversationState
    request: RequestState
    requirements: RequirementState
    preference_memory: PreferenceMemoryState
    control: ControlState
    plan: PlanState
    requirement_patch: dict[str, Any]
    preference_evidence_patch: list[dict[str, Any]]
    validation_errors: list[str]
