from __future__ import annotations

import math
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from langgraph_travel.state.reducers import merge_mapping

from .cache import PreferenceCache
from .models import PreferenceEvidence, PreferenceRecord, PreferenceSnapshot
from .registry import get_preference_definition, inject_registered_preference
from .repository import PreferenceRepository


class PreferenceService:
    def __init__(
        self,
        repository: PreferenceRepository,
        cache: PreferenceCache | None = None,
        *,
        active_threshold: float = 0.72,
        inferred_half_life_days: float = 90.0,
        multi_value_margin: float = 0.08,
        multi_value_limit: int = 3,
        defer_inferred: bool = False,
    ) -> None:
        self.repository = repository
        self.cache = cache
        self.active_threshold = active_threshold
        self.inferred_half_life_days = inferred_half_life_days
        self.multi_value_margin = multi_value_margin
        self.multi_value_limit = multi_value_limit
        self.defer_inferred = defer_inferred

    def load_snapshot(self, user_id: str) -> PreferenceSnapshot:
        if self.cache is not None:
            try:
                cached = self.cache.get(user_id)
                if cached is not None:
                    return cached
            except Exception:
                pass
        snapshot = self.repository.load_snapshot(user_id)
        if self.cache is not None:
            try:
                self.cache.set(snapshot)
            except Exception:
                pass
        return snapshot

    def match(
        self,
        snapshot: PreferenceSnapshot,
        trip_context: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        context = trip_context or {}
        matches: list[dict[str, Any]] = []
        for preference in snapshot.preferences:
            if preference.status != "active" or preference.confidence < self.active_threshold:
                continue
            context_score = _context_score(preference.scope, context)
            if context_score <= 0:
                continue
            recency = _recency(preference, self.inferred_half_life_days)
            score = round(context_score * preference.confidence * (0.7 + 0.3 * recency), 4)
            matches.append(
                {
                    **preference.model_dump(mode="json"),
                    "context_score": context_score,
                    "recency_score": recency,
                    "injection_score": score,
                }
            )
        return sorted(matches, key=lambda item: item["injection_score"], reverse=True)

    def resolve(
        self,
        turn_preferences: dict[str, Any],
        matched: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        effective: dict[str, Any] = {}
        provenance: dict[str, Any] = {}
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in matched:
            grouped.setdefault(str(item["preference_key"]), []).append(item)
        for key, items in grouped.items():
            selected = [items[0]]
            definition = get_preference_definition(key)
            supports_multiple = bool(definition and definition.multi_value) or key in {
                "flight.airline",
                "itinerary.interests",
            }
            if supports_multiple:
                selected.extend(
                    item
                    for item in items[1 : self.multi_value_limit]
                    if items[0]["injection_score"] - item["injection_score"]
                    <= self.multi_value_margin
                )
            values = [item["preference_value"] for item in selected]
            injected_value: Any = values if len(values) > 1 else values[0]
            if _inject(effective, key, injected_value):
                provenance[key] = [
                    {
                        "source": "long_term",
                        "preference_id": item["preference_id"],
                        "profile_score": item["injection_score"],
                        "scope": item["scope"],
                    }
                    for item in selected
                ]
        effective = merge_mapping(effective, deepcopy(turn_preferences))
        for key in _flatten_keys(turn_preferences):
            provenance[key] = {"source": "current_turn"}
        return effective, provenance

    def record(self, evidence: PreferenceEvidence) -> int:
        if self.defer_inferred and evidence.evidence_type == "repeated_request":
            return self.repository.append_evidence(evidence)
        if evidence.evidence_type in {
            "explicit_current_only",
            "behavioral_observation",
            "system_generated",
        }:
            return self.repository.append_evidence(evidence)
        version = self.repository.record_evidence(evidence)
        if self.cache is not None:
            try:
                fresh = self.repository.load_snapshot(evidence.user_id)
                self.cache.set(fresh)
            except Exception:
                try:
                    self.cache.delete(evidence.user_id)
                except Exception:
                    pass
        return version

    def process_pending(self, limit: int = 100) -> int:
        return self.repository.process_pending(limit)

    def refresh_pending_cache(self, limit: int = 100) -> int:
        events = self.repository.pending_cache_refreshes(limit)
        completed: list[int] = []
        for event in events:
            try:
                if self.cache is not None:
                    snapshot = self.repository.load_snapshot(event["user_id"])
                    self.cache.set(snapshot)
                completed.append(int(event["outbox_id"]))
            except Exception:
                continue
        self.repository.mark_cache_refreshed(completed)
        return len(completed)


def _context_score(scope: dict[str, Any], context: dict[str, Any]) -> float:
    if not scope:
        return 0.75
    known = 0
    matched = 0
    for key, expected in scope.items():
        actual = context.get(key)
        if actual in (None, "", "unknown"):
            continue
        known += 1
        if actual != expected:
            return 0.0
        matched += 1
    if known == 0:
        return 0.55
    return 1.0 if matched == len(scope) else 0.8


def _recency(preference: PreferenceRecord, half_life_days: float) -> float:
    if preference.last_evidence_at is None:
        return 0.5
    value = preference.last_evidence_at
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    age_days = max((datetime.now(timezone.utc) - value).total_seconds() / 86400.0, 0.0)
    return round(math.pow(0.5, age_days / max(half_life_days, 1.0)), 4)


def _inject(target: dict[str, Any], key: str, value: Any) -> bool:
    if inject_registered_preference(target, key, value):
        return True
    # Unknown managed-domain memories remain available as evidence/profile
    # records, but cannot affect a real query until a registry entry exists.
    if key.startswith(("hotel.", "flight.", "itinerary.")):
        return False
    aliases = {
        "travel.pace": "pace",
        "itinerary.interests": "interests",
    }
    target[aliases.get(key, key)] = deepcopy(value)
    return True


def _flatten_keys(value: dict[str, Any], prefix: str = "") -> list[str]:
    result: list[str] = []
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            result.extend(_flatten_keys(item, path))
        else:
            result.append(path)
    return result
