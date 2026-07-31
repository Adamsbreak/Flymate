from __future__ import annotations

from langgraph_travel.preferences import (
    InMemoryPreferenceRepository,
    PreferenceService,
    TurnInterpretation,
)
from langgraph_travel.state import create_initial_state
from langgraph_travel.workflow import build_travel_graph


class FakeTurnInterpreter:
    def __init__(self) -> None:
        self.calls = 0

    def interpret(self, message, structured=None):
        self.calls += 1
        return TurnInterpretation(
            intent="full_plan",
            confidence=0.94,
            constraints={"destination_city": "上海", "days": 3},
            preferences={"pace": "slow"},
            trip_context={"purpose": "business", "companions": "solo"},
            preference_evidence=[
                {
                    "preference_key": "hotel.brand",
                    "preference_value": "希尔顿",
                    "scope": {"purpose": "business"},
                    "evidence_type": "repeated_request",
                    "classifier_confidence": 0.65,
                }
            ],
            target_domains=["flight", "hotel", "itinerary"],
        )


def test_one_interpreter_call_populates_request_and_preference_evidence() -> None:
    interpreter = FakeTurnInterpreter()
    repository = InMemoryPreferenceRepository()
    service = PreferenceService(repository, defer_inferred=True)
    graph = build_travel_graph(
        preference_service=service,
        turn_interpreter=interpreter,
    )

    result = graph.invoke(
        create_initial_state(
            "我要去上海出差，想住希尔顿",
            user_id="interpreter-user",
        )
    )

    assert interpreter.calls == 1
    assert result["request"]["intent"] == "full_plan"
    assert result["requirements"]["constraints"]["destination_city"] == "上海"
    assert result["requirements"]["effective_preferences"]["pace"] == "slow"
    assert result["preference_memory"]["evidence_to_record"][0][
        "preference_key"
    ] == "hotel.brand"
    assert repository.load_snapshot("interpreter-user").preferences == []
    assert service.process_pending() == 1
