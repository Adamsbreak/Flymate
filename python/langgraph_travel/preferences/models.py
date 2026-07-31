from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


PreferenceStatus = Literal["candidate", "active", "rejected"]
EvidenceType = Literal[
    "explicit_long_term",
    "explicit_current_only",
    "repeated_request",
    "explicit_rejection",
    "behavioral_observation",
    "system_generated",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PreferenceEvidence(BaseModel):
    event_id: str = Field(default_factory=lambda: f"prefevt_{uuid4().hex}")
    user_id: str
    preference_key: str
    preference_value: Any
    scope: dict[str, Any] = Field(default_factory=dict)
    evidence_type: EvidenceType
    evidence_weight: float = 0.0
    classifier_confidence: float | None = None
    conversation_id: str | None = None
    goal_id: str | None = None
    turn_id: str | None = None
    occurred_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PreferenceRecord(BaseModel):
    preference_id: int | str
    user_id: str
    preference_key: str
    preference_value: Any
    scope: dict[str, Any] = Field(default_factory=dict)
    status: PreferenceStatus = "candidate"
    confidence: float = 0.5
    evidence_count: int = 0
    distinct_goal_count: int = 0
    last_evidence_at: datetime | None = None
    activated_at: datetime | None = None
    updated_at: datetime = Field(default_factory=utc_now)


class PreferenceSnapshot(BaseModel):
    user_id: str
    profile_version: int = 0
    preferences: list[PreferenceRecord] = Field(default_factory=list)
    source: Literal["redis", "postgresql", "memory", "fallback", "none"] = "none"
    loaded_at: datetime = Field(default_factory=utc_now)
