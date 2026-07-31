from __future__ import annotations

from typing import Protocol

from .models import PreferenceSnapshot


class PreferenceCache(Protocol):
    def get(self, user_id: str) -> PreferenceSnapshot | None: ...
    def set(self, snapshot: PreferenceSnapshot) -> None: ...
    def delete(self, user_id: str) -> None: ...


class InMemoryPreferenceCache:
    def __init__(self) -> None:
        self._values: dict[str, PreferenceSnapshot] = {}

    def get(self, user_id: str) -> PreferenceSnapshot | None:
        value = self._values.get(user_id)
        return value.model_copy(deep=True) if value else None

    def set(self, snapshot: PreferenceSnapshot) -> None:
        current = self._values.get(snapshot.user_id)
        if current is not None and current.profile_version > snapshot.profile_version:
            return
        self._values[snapshot.user_id] = snapshot.model_copy(deep=True)

    def delete(self, user_id: str) -> None:
        self._values.pop(user_id, None)


class RedisPreferenceCache:
    """Versioned user preference snapshot cache.

    Redis is disposable: callers must fall back to PostgreSQL on any cache error.
    """

    def __init__(
        self,
        client,
        *,
        key_prefix: str = "travel:preferences:active:",
        ttl_seconds: int = 3600,
    ) -> None:
        self.client = client
        self.key_prefix = key_prefix
        self.ttl_seconds = ttl_seconds

    def get(self, user_id: str) -> PreferenceSnapshot | None:
        raw = self.client.get(self._key(user_id))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        snapshot = PreferenceSnapshot.model_validate_json(raw)
        snapshot.source = "redis"
        return snapshot

    def set(self, snapshot: PreferenceSnapshot) -> None:
        value = snapshot.model_copy(deep=True)
        value.source = "redis"
        key = self._key(snapshot.user_id)
        serialized = value.model_dump_json()
        while True:
            with self.client.pipeline() as pipe:
                try:
                    pipe.watch(key)
                    current = pipe.get(key)
                    if isinstance(current, bytes):
                        current = current.decode("utf-8")
                    if current is not None:
                        cached = PreferenceSnapshot.model_validate_json(current)
                        if cached.profile_version > snapshot.profile_version:
                            pipe.unwatch()
                            return
                    pipe.multi()
                    pipe.set(key, serialized, ex=self.ttl_seconds)
                    pipe.execute()
                    return
                except Exception as exc:
                    if exc.__class__.__name__ == "WatchError":
                        continue
                    raise

    def delete(self, user_id: str) -> None:
        self.client.delete(self._key(user_id))

    def _key(self, user_id: str) -> str:
        return f"{self.key_prefix}{user_id}"
