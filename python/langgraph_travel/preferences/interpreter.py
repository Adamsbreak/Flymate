from __future__ import annotations

import json
import re
from typing import Any, Protocol

from pydantic import BaseModel, Field

from langgraph_travel.state.reducers import merge_mapping

from .registry import (
    flight_preference_catalog,
    hotel_preference_catalog,
    itinerary_preference_catalog,
)


class TurnInterpretation(BaseModel):
    intent: str | None = None
    confidence: float = 0.0
    constraints: dict[str, Any] = Field(default_factory=dict)
    preferences: dict[str, Any] = Field(default_factory=dict)
    trip_context: dict[str, Any] = Field(default_factory=dict)
    preference_evidence: list[dict[str, Any]] = Field(default_factory=list)
    target_domains: list[str] = Field(default_factory=list)


class TurnInterpreter(Protocol):
    def interpret(
        self,
        message: str,
        structured: dict[str, Any] | None = None,
    ) -> TurnInterpretation: ...


class LLMTurnInterpreter:
    """One LLM call for intent, requirements, context, and preference evidence."""

    def interpret(
        self,
        message: str,
        structured: dict[str, Any] | None = None,
    ) -> TurnInterpretation:
        from tools import llm_api

        if not llm_api.llm_ready() or getattr(
            llm_api.settings, "LLM_PROVIDER", ""
        ) == "mock":
            raise RuntimeError("LLM provider is not configured")
        raw = llm_api.chat_completion(
            prompt=_prompt(message, structured or {}),
            system_prompt=(
                "You are the request interpreter for a Chinese travel-planning "
                "LangGraph. Return one strict JSON object only."
            ),
            temperature=0,
            max_tokens=1600,
        )
        return TurnInterpretation.model_validate(_load_json(raw))


def merge_interpretation(
    interpreted: TurnInterpretation,
    supplied: dict[str, Any],
) -> dict[str, Any]:
    """Explicit structured input wins over model-derived fields."""

    derived = {
        "intent": interpreted.intent,
        "confidence": interpreted.confidence,
        "constraints": interpreted.constraints,
        "preferences": interpreted.preferences,
        "trip_context": interpreted.trip_context,
        "preference_evidence": interpreted.preference_evidence,
        "target_domains": interpreted.target_domains,
    }
    derived = {key: value for key, value in derived.items() if value not in (None, "", [], {})}
    return merge_mapping(derived, supplied)


def _prompt(message: str, structured: dict[str, Any]) -> str:
    supported_hotel_preferences = json.dumps(
        hotel_preference_catalog(),
        ensure_ascii=False,
    )
    supported_flight_preferences = json.dumps(
        flight_preference_catalog(),
        ensure_ascii=False,
    )
    supported_itinerary_preferences = json.dumps(
        itinerary_preference_catalog(),
        ensure_ascii=False,
    )
    return f"""
Parse this travel-planning turn into exactly one JSON object:

{{
  "intent": "query | full_plan | revise | clarify",
  "confidence": 0.0,
  "constraints": {{}},
  "preferences": {{}},
  "trip_context": {{
    "purpose": "business | personal | family | unknown",
    "companions": "solo | couple | family | friends | colleagues | unknown",
    "budget_level": "low | medium | high | unknown"
  }},
  "preference_evidence": [
    {{
      "preference_key": "hotel.brand",
      "preference_value": "normalized value",
      "scope": {{}},
      "evidence_type": "explicit_long_term | explicit_current_only | repeated_request | explicit_rejection",
      "evidence_weight": 0.0,
      "classifier_confidence": 0.0
    }}
  ],
  "target_domains": ["flight", "hotel", "itinerary"]
}}

Rules:
- A reason-bound request such as "because the meeting is there, stay at Hilton"
  is current-trip-only, not a durable brand preference.
- Explicit future language such as "always prioritize Hilton in future" is
  explicit_long_term.
- An ambiguous statement such as "I want Hilton" may be weak repeated_request
  evidence, but must not be activated by this single statement.
- Explicit rejection must identify the rejected preference value.
- Do not infer preference evidence from a system recommendation or from silence.
- For hotel preference evidence, use only a preference_key from this registry:
  {supported_hotel_preferences}
- For flight preference evidence, use only a preference_key from this registry:
  {supported_flight_preferences}
- For itinerary preference evidence, use only a preference_key from this registry:
  {supported_itinerary_preferences}
- If a hotel preference does not fit the registry, do not force it into a known
  key. Keep it out of preference_evidence; the current-turn request may still be
  represented in constraints or preferences.
- Keep hard trip requirements in constraints and soft current-turn choices in
  preferences.
- Do not invent missing facts; use unknown for missing context.

User message:
{message}

Caller-supplied structured input:
{json.dumps(structured, ensure_ascii=False)}
""".strip()


def _load_json(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        text = match.group(0)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("turn interpretation must be a JSON object")
    return value
