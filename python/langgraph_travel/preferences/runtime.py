from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from .cache import InMemoryPreferenceCache, RedisPreferenceCache
from .repository import InMemoryPreferenceRepository, PostgresPreferenceRepository
from .service import PreferenceService


def build_preference_service_from_env(
    *,
    allow_in_memory_fallback: bool = False,
) -> PreferenceService:
    python_root = Path(__file__).resolve().parents[2]
    load_dotenv(python_root / ".env")
    load_dotenv(python_root / ".env.local", override=False)
    postgres_dsn = os.getenv("TRAVEL_POSTGRES_DSN", "").strip()
    redis_url = os.getenv("TRAVEL_REDIS_URL", "").strip()

    if postgres_dsn:
        repository = PostgresPreferenceRepository.from_dsn(
            postgres_dsn,
            min_size=int(os.getenv("TRAVEL_POSTGRES_POOL_MIN", "1")),
            max_size=int(os.getenv("TRAVEL_POSTGRES_POOL_MAX", "10")),
        )
    elif allow_in_memory_fallback:
        repository = InMemoryPreferenceRepository()
    else:
        raise RuntimeError(
            "TRAVEL_POSTGRES_DSN is required for durable preference memory"
        )

    if redis_url:
        import redis

        cache = RedisPreferenceCache(
            redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            ),
            ttl_seconds=int(os.getenv("TRAVEL_PREFERENCE_CACHE_TTL", "3600")),
        )
    elif allow_in_memory_fallback:
        cache = InMemoryPreferenceCache()
    else:
        cache = None
    return PreferenceService(
        repository,
        cache,
        defer_inferred=os.getenv("TRAVEL_DEFER_INFERRED_PREFERENCES", "true").lower()
        in {"1", "true", "yes", "on"},
    )
