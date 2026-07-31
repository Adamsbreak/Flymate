from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pytest
from dotenv import load_dotenv

from langgraph_travel.preferences import (
    PostgresPreferenceRepository,
    PreferenceEvidence,
    PreferenceService,
)


load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _dsn() -> str:
    value = os.getenv("TRAVEL_POSTGRES_DSN", "").strip()
    if not value:
        pytest.skip("TRAVEL_POSTGRES_DSN is not configured")
    return value


def test_postgres_preference_round_trip_and_idempotency() -> None:
    from psycopg_pool import ConnectionPool

    user_id = f"pytest-pref-{uuid4().hex}"
    event_id = f"pytest-event-{uuid4().hex}"
    pool = ConnectionPool(_dsn(), min_size=1, max_size=2, open=True)
    repository = PostgresPreferenceRepository(pool)
    service = PreferenceService(repository)
    try:
        evidence = PreferenceEvidence(
            event_id=event_id,
            user_id=user_id,
            preference_key="hotel.brand",
            preference_value="全季",
            evidence_type="explicit_long_term",
            classifier_confidence=0.96,
            goal_id="pytest-goal-one",
            turn_id="pytest-turn-one",
        )
        first_version = service.record(evidence)
        duplicate_version = service.record(evidence)
        snapshot = service.load_snapshot(user_id)

        assert first_version == 1
        assert duplicate_version == 1
        assert snapshot.source == "postgresql"
        assert snapshot.profile_version == 1
        assert snapshot.preferences[0].preference_value == "全季"
        assert snapshot.preferences[0].status == "active"
        assert snapshot.preferences[0].confidence == 0.96
    finally:
        _cleanup(pool, user_id)
        pool.close()


def test_postgres_deferred_evidence_worker_materializes_candidate() -> None:
    from psycopg_pool import ConnectionPool

    user_id = f"pytest-pref-{uuid4().hex}"
    pool = ConnectionPool(_dsn(), min_size=1, max_size=2, open=True)
    repository = PostgresPreferenceRepository(pool)
    service = PreferenceService(repository, defer_inferred=True)
    try:
        service.record(
            PreferenceEvidence(
                event_id=f"pytest-event-{uuid4().hex}",
                user_id=user_id,
                preference_key="hotel.brand",
                preference_value="希尔顿",
                evidence_type="repeated_request",
                goal_id="pytest-goal-one",
            )
        )
        assert service.load_snapshot(user_id).preferences == []

        assert service.process_pending(limit=10) == 1
        snapshot = service.load_snapshot(user_id)
        assert snapshot.profile_version == 1
        assert snapshot.preferences[0].status == "candidate"
        assert snapshot.preferences[0].evidence_count == 1
    finally:
        _cleanup(pool, user_id)
        pool.close()


def _cleanup(pool, user_id: str) -> None:
    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "delete from preference_outbox where user_id = %s", (user_id,)
                )
                cur.execute(
                    "delete from preference_evidence where user_id = %s", (user_id,)
                )
                cur.execute(
                    "delete from preference_profiles where user_id = %s", (user_id,)
                )
