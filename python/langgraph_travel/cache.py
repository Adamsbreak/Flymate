from __future__ import annotations

import json
import threading
import time
from copy import deepcopy
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class TTLCache:
    def __init__(self, ttl_seconds: int = 900, max_size: int = 256) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._values: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()

    def get_or_set(self, key: str, factory: Callable[[], T]) -> T:
        now = time.monotonic()
        with self._lock:
            cached = self._values.get(key)
            if cached and now - cached[0] <= self.ttl_seconds:
                return deepcopy(cached[1])

        value = factory()
        with self._lock:
            if len(self._values) >= self.max_size:
                oldest_key = min(self._values, key=lambda item: self._values[item][0])
                self._values.pop(oldest_key, None)
            self._values[key] = (now, deepcopy(value))
        return value

    def clear(self) -> None:
        with self._lock:
            self._values.clear()


def cache_key(name: str, **kwargs: Any) -> str:
    payload = json.dumps(kwargs, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    return f"{name}:{payload}"


tool_cache = TTLCache(ttl_seconds=900, max_size=512)
