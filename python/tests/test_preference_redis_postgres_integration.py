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
    RedisPreferenceCache,
)
from langgraph_travel.preferences.models import PreferenceSnapshot
from langgraph_travel.state import create_initial_state
from langgraph_travel.workflow import build_travel_graph


PYTHON_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PYTHON_ROOT / ".env")
load_dotenv(PYTHON_ROOT / ".env.local", override=False)


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        pytest.skip(f"{name} is not configured")
    return value


def test_postgres_profile_is_cached_in_real_redis_and_used_by_new_thread() -> None:
    import redis
    from psycopg_pool import ConnectionPool

    user_id = f"pytest-redis-pg-{uuid4().hex}"
    postgres_pool = ConnectionPool(
        _required_env("TRAVEL_POSTGRES_DSN"),
        min_size=1,
        max_size=2,
        open=True,
    )
    redis_client = redis.Redis.from_url(
        _required_env("TRAVEL_REDIS_URL"),
        decode_responses=True,
    )
    cache = RedisPreferenceCache(redis_client, ttl_seconds=300)
    repository = PostgresPreferenceRepository(postgres_pool)
    service = PreferenceService(repository, cache)
    try:
        assert redis_client.ping() is True
        version = service.record(
            PreferenceEvidence(
                event_id=f"pytest-event-{uuid4().hex}",
                user_id=user_id,
                preference_key="hotel.brand",
                preference_value="全季",
                evidence_type="explicit_long_term",
                classifier_confidence=0.95,
                goal_id="old-goal",
            )
        )
        assert version == 1

        cached = cache.get(user_id)
        assert cached is not None
        assert cached.profile_version == 1
        assert cached.preferences[0].preference_value == "全季"

        cache.set(PreferenceSnapshot(user_id=user_id, profile_version=0))
        assert cache.get(user_id).profile_version == 1

        graph = build_travel_graph(preference_service=service)
        result = graph.invoke(
            create_initial_state(
                "规划一次杭州旅行",
                {
                    "intent": "full_plan",
                    "constraints": {"destination_city": "杭州", "days": 3},
                },
                user_id=user_id,
                goal_id="new-goal",
            )
        )
        assert result["preference_memory"]["source"] == "redis"
        assert result["requirements"]["effective_preferences"][
            "hotel_requirement"
        ]["api_search"]["keywords"] == ["全季"]
    finally:
        cache.delete(user_id)
        with postgres_pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    "delete from preference_outbox where user_id = %s", (user_id,)
                )
                conn.execute(
                    "delete from preference_evidence where user_id = %s", (user_id,)
                )
                conn.execute(
                    "delete from preference_profiles where user_id = %s", (user_id,)
                )
        postgres_pool.close()
