from __future__ import annotations

from copy import deepcopy
from typing import Any


def merge_mapping(current: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge a requirement patch without deleting unrelated values."""

    result = deepcopy(current)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_mapping(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result
