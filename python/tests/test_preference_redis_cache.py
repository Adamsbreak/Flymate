from __future__ import annotations

import fakeredis

from langgraph_travel.preferences import RedisPreferenceCache
from langgraph_travel.preferences.models import PreferenceRecord, PreferenceSnapshot


def test_redis_snapshot_round_trip_and_user_isolation() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    cache = RedisPreferenceCache(client, ttl_seconds=60)
    cache.set(
        PreferenceSnapshot(
            user_id="u1",
            profile_version=3,
            preferences=[
                PreferenceRecord(
                    preference_id=1,
                    user_id="u1",
                    preference_key="hotel.brand",
                    preference_value="全季",
                    status="active",
                    confidence=0.92,
                )
            ],
        )
    )

    assert cache.get("u2") is None
    loaded = cache.get("u1")
    assert loaded is not None
    assert loaded.source == "redis"
    assert loaded.profile_version == 3
    assert loaded.preferences[0].preference_value == "全季"

    cache.delete("u1")
    assert cache.get("u1") is None


def test_older_snapshot_cannot_overwrite_newer_cached_version() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    cache = RedisPreferenceCache(client, ttl_seconds=60)
    cache.set(PreferenceSnapshot(user_id="u1", profile_version=5))
    cache.set(PreferenceSnapshot(user_id="u1", profile_version=4))

    loaded = cache.get("u1")
    assert loaded is not None
    assert loaded.profile_version == 5
