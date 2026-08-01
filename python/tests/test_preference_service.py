from __future__ import annotations

from langgraph_travel.preferences import (
    InMemoryPreferenceCache,
    InMemoryPreferenceRepository,
    PreferenceEvidence,
    PreferenceService,
)
from langgraph_travel.state import create_initial_state
from langgraph_travel.workflow import build_travel_graph


def _service():
    repository = InMemoryPreferenceRepository()
    cache = InMemoryPreferenceCache()
    return repository, cache, PreferenceService(repository, cache)


def test_explicit_preference_is_immediately_active_and_cache_is_refreshed() -> None:
    repository, cache, service = _service()
    cache.set(repository.load_snapshot("u1"))

    version = service.record(
        PreferenceEvidence(
            user_id="u1",
            preference_key="hotel.brand",
            preference_value="全季",
            evidence_type="explicit_long_term",
            classifier_confidence=0.94,
            goal_id="g1",
        )
    )

    assert version == 1
    cached = cache.get("u1")
    assert cached is not None
    assert cached.profile_version == 1
    snapshot = service.load_snapshot("u1")
    assert snapshot.profile_version == 1
    assert snapshot.preferences[0].status == "active"
    assert snapshot.preferences[0].confidence == 0.94


def test_repeated_mentions_remain_candidate_until_threshold() -> None:
    repository, _cache, service = _service()

    for index in range(2):
        service.record(
            PreferenceEvidence(
                event_id=f"event-{index}",
                user_id="u1",
                preference_key="hotel.brand",
                preference_value="希尔顿",
                evidence_type="repeated_request",
                goal_id=f"goal-{index}",
            )
        )

    snapshot = repository.load_snapshot("u1")
    assert snapshot.preferences[0].status == "candidate"
    assert snapshot.preferences[0].distinct_goal_count == 2

    for index in range(2, 4):
        service.record(
            PreferenceEvidence(
                event_id=f"event-{index}",
                user_id="u1",
                preference_key="hotel.brand",
                preference_value="希尔顿",
                evidence_type="repeated_request",
                goal_id=f"goal-{index}",
            )
        )

    snapshot = repository.load_snapshot("u1")
    assert snapshot.preferences[0].status == "active"
    assert snapshot.preferences[0].confidence >= 0.72


def test_inferred_evidence_can_be_deferred_to_worker() -> None:
    repository = InMemoryPreferenceRepository()
    service = PreferenceService(repository, defer_inferred=True)
    service.record(
        PreferenceEvidence(
            user_id="u1",
            preference_key="hotel.brand",
            preference_value="希尔顿",
            evidence_type="repeated_request",
            goal_id="goal-1",
        )
    )

    assert repository.load_snapshot("u1").preferences == []
    assert service.process_pending() == 1
    snapshot = repository.load_snapshot("u1")
    assert snapshot.preferences[0].status == "candidate"


def test_graph_injects_active_brand_into_effective_hotel_query_preferences() -> None:
    _repository, _cache, service = _service()
    service.record(
        PreferenceEvidence(
            user_id="u1",
            preference_key="hotel.brand",
            preference_value="全季",
            evidence_type="explicit_long_term",
            classifier_confidence=0.93,
            goal_id="old-goal",
        )
    )
    graph = build_travel_graph(preference_service=service)
    state = create_initial_state(
        "规划上海三日游",
        {
            "intent": "full_plan",
            "strategy": "poi_first",
            "trip_context": {"purpose": "personal"},
            "constraints": {"destination_city": "上海", "days": 3},
        },
        user_id="u1",
    )

    result = graph.invoke(state)

    hotel_requirement = result["requirements"]["effective_preferences"][
        "hotel_requirement"
    ]
    assert hotel_requirement["api_search"]["keywords"] == ["全季"]
    assert hotel_requirement["filters"]["brand_aliases"] == ["全季"]
    assert result["requirements"]["preference_snapshot_version"] == "1"
    assert result["preference_memory"]["source"] == "memory"


def test_current_turn_preference_overrides_long_term_brand() -> None:
    _repository, _cache, service = _service()
    service.record(
        PreferenceEvidence(
            user_id="u1",
            preference_key="hotel.brand",
            preference_value="全季",
            evidence_type="explicit_long_term",
            classifier_confidence=0.93,
        )
    )
    graph = build_travel_graph(preference_service=service)
    state = create_initial_state(
        "这次住希尔顿",
        {
            "intent": "full_plan",
            "constraints": {"destination_city": "上海"},
            "preferences": {
                "hotel_requirement": {
                    "api_search": {"keywords": ["希尔顿"]},
                    "filters": {"brand_aliases": ["希尔顿"]},
                }
            },
        },
        user_id="u1",
    )

    result = graph.invoke(state)

    effective = result["requirements"]["effective_preferences"]
    assert effective["hotel_requirement"]["api_search"]["keywords"] == ["希尔顿"]
    assert service.load_snapshot("u1").preferences[0].preference_value == "全季"


def test_close_brand_scores_are_injected_together_without_clarify() -> None:
    _repository, _cache, service = _service()
    for brand, confidence in [("全季", 0.92), ("希尔顿", 0.89)]:
        service.record(
            PreferenceEvidence(
                user_id="u1",
                preference_key="hotel.brand",
                preference_value=brand,
                evidence_type="explicit_long_term",
                classifier_confidence=confidence,
            )
        )

    snapshot = service.load_snapshot("u1")
    matched = service.match(snapshot, {})
    effective, provenance = service.resolve({}, matched)

    assert effective["hotel_requirement"]["api_search"]["keywords"] == [
        "全季",
        "希尔顿",
    ]
    assert len(provenance["hotel.brand"]) == 2


def test_recorded_explicit_evidence_is_visible_to_a_new_thread() -> None:
    repository, _cache, service = _service()
    first_graph = build_travel_graph(preference_service=service)
    first = create_initial_state(
        "以后优先住全季",
        {
            "intent": "query",
            "preference_evidence": [
                {
                    "preference_key": "hotel.brand",
                    "preference_value": "全季",
                    "evidence_type": "explicit_long_term",
                    "classifier_confidence": 0.96,
                }
            ],
        },
        user_id="u1",
        goal_id="goal-one",
        turn_id="turn-one",
    )
    first_graph.invoke(first)

    assert repository.load_snapshot("u1").profile_version == 1
    second_graph = build_travel_graph(preference_service=service)
    second = create_initial_state(
        "规划下一次旅行",
        {
            "intent": "full_plan",
            "constraints": {"destination_city": "杭州"},
        },
        user_id="u1",
        goal_id="goal-two",
    )
    result = second_graph.invoke(second)

    assert result["requirements"]["effective_preferences"]["hotel_requirement"][
        "api_search"
    ]["keywords"] == ["全季"]


def test_unregistered_hotel_memory_is_not_injected_into_execution_preferences() -> None:
    _repository, _cache, service = _service()
    service.record(
        PreferenceEvidence(
            user_id="u1",
            preference_key="hotel.unreviewed_custom_key",
            preference_value="不可直接执行",
            evidence_type="explicit_long_term",
            classifier_confidence=0.95,
        )
    )

    snapshot = service.load_snapshot("u1")
    effective, provenance = service.resolve({}, service.match(snapshot, {}))

    assert "hotel.unreviewed_custom_key" not in effective
    assert "hotel.unreviewed_custom_key" not in provenance


def test_registered_itinerary_memory_is_injected_and_unknown_key_is_not() -> None:
    _repository, _cache, service = _service()
    service.record(
        PreferenceEvidence(
            user_id="u1",
            preference_key="itinerary.environment",
            preference_value="indoor",
            evidence_type="explicit_long_term",
            classifier_confidence=0.95,
        )
    )
    service.record(
        PreferenceEvidence(
            user_id="u1",
            preference_key="itinerary.unreviewed_custom_key",
            preference_value="不可直接执行",
            evidence_type="explicit_long_term",
            classifier_confidence=0.95,
        )
    )

    snapshot = service.load_snapshot("u1")
    effective, provenance = service.resolve({}, service.match(snapshot, {}))

    assert effective["itinerary_requirement"]["environment"] == "indoor"
    assert "itinerary.environment" in provenance
    assert "itinerary.unreviewed_custom_key" not in effective
    assert "itinerary.unreviewed_custom_key" not in provenance
