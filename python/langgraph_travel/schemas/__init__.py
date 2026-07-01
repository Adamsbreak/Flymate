from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


AgentName = Literal["flight", "hotel", "itinerary", "critic"]


class TravelConstraints(BaseModel):
    trip_type: str = "domestic"
    departure_city: str | None = None
    destination_city: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    days: int | None = None
    nights: int | None = None
    people_count: int = 1
    budget_total: float | None = None
    currency: str = "CNY"
    pace: str | None = None
    hard_constraints: list[str] = Field(default_factory=list)


class HotelAPISearch(BaseModel):
    destination_city: str | None = None
    check_in: str | None = None
    check_out: str | None = None
    poi_name: str | None = None
    keywords: list[str] = Field(default_factory=list)
    hotel_stars: str | None = None
    hotel_types: str | None = None
    bed_types: list[str] = Field(default_factory=list)
    max_price: float | None = None
    sort: str | None = None


class HotelFilters(BaseModel):
    require_brand_match: bool = False
    brand_aliases: list[str] = Field(default_factory=list)
    max_price_per_night: float | None = None
    min_user_rating: float | None = None
    max_anchor_distance_km: float | None = None
    required_amenities: list[str] = Field(default_factory=list)
    opened_after: int | None = None
    renovated_after: int | None = None


class HotelRanking(BaseModel):
    prefer_quiet: bool = False
    prefer_safe_at_night: bool = False
    prefer_subway_access: bool = False
    prefer_new_hotel: bool = False
    avoid_remote_area: bool = False
    review_keywords: list[str] = Field(default_factory=list)
    negative_review_avoid: list[str] = Field(default_factory=list)


class HotelRequirement(BaseModel):
    api_search: HotelAPISearch = Field(default_factory=HotelAPISearch)
    filters: HotelFilters = Field(default_factory=HotelFilters)
    ranking: HotelRanking = Field(default_factory=HotelRanking)
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class PoiIntent(BaseModel):
    name: str
    day_hint: int | None = None
    slot_hint: str | None = None
    hard: bool = True


class DayIntent(BaseModel):
    day: int
    intent: str
    area: str | None = None


class ItineraryRequirement(BaseModel):
    themes: list[str] = Field(default_factory=list)
    must_include: list[PoiIntent] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    pace: str = "normal"
    party: dict[str, Any] = Field(default_factory=dict)
    daily_intents: list[DayIntent] = Field(default_factory=list)
    daypart_prefs: dict[str, str] = Field(default_factory=dict)
    meal_prefs: dict[str, Any] = Field(default_factory=dict)
    geo_anchors: list[str] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class TravelPreferences(BaseModel):
    interests: list[str] = Field(default_factory=list)
    hotel_preference: str | None = None
    hotel_requirement: HotelRequirement = Field(default_factory=HotelRequirement)
    itinerary_requirement: ItineraryRequirement = Field(default_factory=ItineraryRequirement)
    flight_preference: str | None = None
    pace: str | None = None
    price_sensitivity: str | None = None
    food_preference: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)


class StateMeta(BaseModel):
    trip_id: str = Field(default_factory=lambda: f"trip_{uuid4().hex[:12]}")
    user_id: str = "user_001"
    state_version: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class Proposal(BaseModel):
    proposal_id: str = Field(default_factory=lambda: f"proposal_{uuid4().hex[:12]}")
    from_agent: str
    target_state: str
    proposal_type: str
    patch: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None
    score_delta: dict[str, Any] | None = None
    side_effects: list[str] = Field(default_factory=list)
    status: str = "submitted"


class Issue(BaseModel):
    issue_id: str = Field(default_factory=lambda: f"issue_{uuid4().hex[:12]}")
    source_agent: str
    type: str
    severity: str
    message: str
    affected_states: list[str] = Field(default_factory=list)
    suggested_fix: str | None = None
    status: str = "open"


class RevisionTask(BaseModel):
    task_id: str = Field(default_factory=lambda: f"task_{uuid4().hex[:12]}")
    target_agent: str
    task_type: str = "revise"
    priority: str = "medium"
    input_state_version: int = 0
    goal: str
    constraints: list[str] = Field(default_factory=list)
    allowed_changes: list[str] = Field(default_factory=list)
    forbidden_changes: list[str] = Field(default_factory=list)
    status: str = "pending"


class Violation(BaseModel):
    violation_id: str = Field(default_factory=lambda: f"vio_{uuid4().hex[:12]}")
    type: str
    component: str
    severity: str = "medium"
    affected_state: str = ""
    suggested_agent: str = ""
    constraint_key: str = ""
    message: str
    retryable: bool = True
    relaxable: bool = False
    evidence: dict[str, Any] = Field(default_factory=dict)


class AgentOutput(BaseModel):
    agent: str
    status: str
    output_type: str
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    proposals: list[Proposal] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)


class AgentState(BaseModel):
    version: int = 0
    status: str = "empty"
    summary: str = ""
    depends_on: list[str] = Field(default_factory=list)
    stale: bool = True


class ActiveState(BaseModel):
    constraints: TravelConstraints = Field(default_factory=TravelConstraints)
    preferences: TravelPreferences = Field(default_factory=TravelPreferences)
    current_plan: dict[str, Any] = Field(default_factory=dict)
    candidate_plans: list[dict[str, Any]] = Field(default_factory=list)
    selected_plan: dict[str, Any] = Field(default_factory=dict)
    current_scores: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    open_issues: list[Issue] = Field(default_factory=list)
    pending_tasks: list[RevisionTask] = Field(default_factory=list)


class WorkingState(BaseModel):
    revision_tasks: list[RevisionTask] = Field(default_factory=list)
    proposals: list[Proposal] = Field(default_factory=list)
    temporary_findings: list[dict[str, Any]] = Field(default_factory=list)
    agent_outputs: list[AgentOutput] = Field(default_factory=list)


class HistorySummary(BaseModel):
    accepted_decisions: list[dict[str, Any]] = Field(default_factory=list)
    rejected_options: list[dict[str, Any]] = Field(default_factory=list)
    important_user_updates: list[dict[str, Any]] = Field(default_factory=list)
    resolved_issues_summary: list[str] = Field(default_factory=list)


class ArchiveRefs(BaseModel):
    flight_candidates: list[dict[str, Any]] = Field(default_factory=list)
    hotel_candidates: list[dict[str, Any]] = Field(default_factory=list)
    itinerary_versions: list[dict[str, Any]] = Field(default_factory=list)
    raw_api_results: list[dict[str, Any]] = Field(default_factory=list)


class RunTrace(BaseModel):
    run_id: str = Field(default_factory=lambda: f"run_{uuid4().hex[:12]}")
    conversation_id: str | None = None
    goal_id: str | None = None
    turn_id: str | None = None
    input_message: str = ""
    intent_type: str = "continue_goal"
    affected_agents: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ended_at: str | None = None
    status: str = "running"


class RoundMemory(BaseModel):
    round_id: str = Field(default_factory=lambda: f"round_{uuid4().hex[:12]}")
    run_id: str
    round_type: str = "initial_plan"
    revision_round: int = 0
    agent_order: list[str] = Field(default_factory=list)
    parallel_agents: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RevisionAttemptMemory(BaseModel):
    attempt_id: str = Field(default_factory=lambda: f"rev_{uuid4().hex[:12]}")
    run_id: str
    violation_signature: list[str] = Field(default_factory=list)
    target_agent: str = ""
    repair_strategy: str = ""
    input_state_version: int = 0
    output_state_version: int = 0
    changed_fields: list[str] = Field(default_factory=list)
    before_summary: str = ""
    after_summary: str = ""
    improvement_score: float | None = None
    status: str = "recorded"


class AgentWorkingMemory(BaseModel):
    run_traces: list[RunTrace] = Field(default_factory=list)
    round_memories: list[RoundMemory] = Field(default_factory=list)
    revision_attempts: list[RevisionAttemptMemory] = Field(default_factory=list)


class ParsedEvent(BaseModel):
    event_type: str
    parsed_constraints: dict[str, Any] = Field(default_factory=dict)
    preferences: dict[str, Any] = Field(default_factory=dict)
    updates: list[dict[str, Any]] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    affected_agents: list[str] = Field(default_factory=list)
    raw_message: str = ""


class TravelPlanState(BaseModel):
    meta: StateMeta = Field(default_factory=StateMeta)
    active: ActiveState = Field(default_factory=ActiveState)
    agent_states: dict[str, AgentState] = Field(
        default_factory=lambda: {
            "flight": AgentState(depends_on=[
                "constraints.departure_city",
                "constraints.destination_city",
                "constraints.start_date",
                "constraints.end_date",
                "constraints.people_count",
            ]),
            "hotel": AgentState(depends_on=[
                "constraints.destination_city",
                "constraints.start_date",
                "constraints.end_date",
                "constraints.people_count",
                "constraints.budget_total",
                "preferences.hotel_preference",
                "preferences.hotel_requirement",
            ]),
            "itinerary": AgentState(depends_on=[
                "constraints.destination_city",
                "constraints.days",
                "preferences.interests",
                "preferences.pace",
                "preferences.itinerary_requirement",
                "flight_state",
                "hotel_state",
            ]),
            "critic": AgentState(depends_on=["active.candidate_plans", "active.open_issues"]),
        }
    )
    working: WorkingState = Field(default_factory=WorkingState)
    agent_memory: AgentWorkingMemory = Field(default_factory=AgentWorkingMemory)
    history_summary: HistorySummary = Field(default_factory=HistorySummary)
    archive_refs: ArchiveRefs = Field(default_factory=ArchiveRefs)
    parsed_event: ParsedEvent | None = None
    final_response: dict[str, Any] = Field(default_factory=dict)
    revision_round: int = 0
    max_revision_rounds: int = 2

    def touch(self) -> None:
        self.meta.updated_at = datetime.now(timezone.utc).isoformat()


class Repository(BaseModel):
    """Placeholder for the future PostgreSQL repository contract."""

    backend: str = "memory"
