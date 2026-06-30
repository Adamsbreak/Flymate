from __future__ import annotations

import socket
import time
from collections.abc import Callable
from typing import Generic, TypeVar

from pydantic import BaseModel, Field


T = TypeVar("T")


class ProviderResult(BaseModel, Generic[T]):
    status: str = Field(description="ok / empty / degraded / failed")
    provider: str
    data: T
    error_type: str = ""
    message: str = ""
    confidence: float = 1.0
    fallback_level: str = "live"

    @property
    def ok(self) -> bool:
        return self.status in {"ok", "empty", "degraded"}


def safe_call(
    *,
    provider_name: str,
    ready: bool,
    live_fn: Callable[[], T],
    fallback_fn: Callable[[], T] | None = None,
    allow_fallback: bool = False,
    retries: int = 1,
    retry_delay_seconds: float = 0.35,
    empty_value: T,
) -> ProviderResult[T]:
    if not ready:
        return _fallback_or_failed(
            provider_name=provider_name,
            fallback_fn=fallback_fn,
            allow_fallback=allow_fallback,
            error_type="not_configured",
            message=f"{provider_name} provider is not configured",
            empty_value=empty_value,
        )

    attempts = max(1, retries + 1)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            data = live_fn()
            if _is_empty(data):
                return _empty_or_fallback(
                    provider_name=provider_name,
                    fallback_fn=fallback_fn,
                    allow_fallback=allow_fallback,
                    empty_value=empty_value,
                )
            return ProviderResult(
                status="ok",
                provider=provider_name,
                data=data,
                confidence=1.0,
                fallback_level="live",
            )
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1 and _is_recoverable(exc):
                time.sleep(retry_delay_seconds * (2**attempt))
                continue
            break

    message = str(last_exc or "unknown provider error")
    return _fallback_or_failed(
        provider_name=provider_name,
        fallback_fn=fallback_fn,
        allow_fallback=allow_fallback,
        error_type=classify_provider_error(last_exc),
        message=f"{provider_name} lookup failed: {message}",
        empty_value=empty_value,
    )


def classify_provider_error(exc: Exception | None) -> str:
    if exc is None:
        return "unknown"

    text = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timeout" in text or "timed out" in text:
        return "timeout"
    if isinstance(exc, PermissionError) or "winerror 10013" in text or "permission" in text:
        return "network_permission_error"
    if isinstance(exc, (ConnectionError, socket.gaierror, socket.timeout)):
        return "network_error"
    if "401" in text or "403" in text or "unauthorized" in text or "forbidden" in text:
        return "auth_error"
    if "429" in text or "rate limit" in text or "too many requests" in text:
        return "rate_limited"
    if "not configured" in text:
        return "not_configured"
    if "no result" in text or "empty" in text:
        return "empty"
    return "provider_error"


def mark_model_provider(data: T, provider: str) -> T:
    if isinstance(data, list):
        for index, item in enumerate(data):
            if hasattr(item, "model_copy"):
                data[index] = item.model_copy(update={"provider": provider})
            elif hasattr(item, "provider"):
                item.provider = provider
    return data


def _empty_or_fallback(
    *,
    provider_name: str,
    fallback_fn: Callable[[], T] | None,
    allow_fallback: bool,
    empty_value: T,
) -> ProviderResult[T]:
    message = f"{provider_name} returned no candidates for the requested query"
    if allow_fallback and fallback_fn is not None:
        data = fallback_fn()
        return ProviderResult(
            status="degraded",
            provider=provider_name,
            data=data,
            error_type="empty",
            message=message,
            confidence=0.45,
            fallback_level="mock",
        )
    return ProviderResult(
        status="empty",
        provider=provider_name,
        data=empty_value,
        error_type="empty",
        message=message,
        confidence=1.0,
        fallback_level="live",
    )


def _fallback_or_failed(
    *,
    provider_name: str,
    fallback_fn: Callable[[], T] | None,
    allow_fallback: bool,
    error_type: str,
    message: str,
    empty_value: T,
) -> ProviderResult[T]:
    if allow_fallback and fallback_fn is not None:
        data = fallback_fn()
        return ProviderResult(
            status="degraded",
            provider=provider_name,
            data=data,
            error_type=error_type,
            message=message,
            confidence=0.45,
            fallback_level="mock",
        )

    return ProviderResult(
        status="failed",
        provider=provider_name,
        data=empty_value,
        error_type=error_type,
        message=message,
        confidence=0.0,
        fallback_level="none",
    )


def _is_empty(data: object) -> bool:
    try:
        return len(data) == 0  # type: ignore[arg-type]
    except TypeError:
        return data in (None, "", {})


def _is_recoverable(exc: Exception) -> bool:
    return classify_provider_error(exc) in {
        "timeout",
        "network_error",
        "network_permission_error",
        "rate_limited",
        "provider_error",
    }
