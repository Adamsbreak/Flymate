from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _default_base_url(provider: str) -> str:
    if provider == "qwen":
        return "https://dashscope.aliyuncs.com/compatible-mode/v1"
    if provider == "minimax":
        return "https://api.minimax.chat/v1"
    return ""


def _default_model(provider: str) -> str:
    if provider == "qwen":
        return "qwen-plus"
    if provider == "minimax":
        return "MiniMax-M2.7"
    return ""


def _as_bool(value: str, default: bool = False) -> bool:
    raw = (value or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


class Settings:
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "").strip()
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", _default_base_url(LLM_PROVIDER)).strip()
    LLM_MODEL: str = os.getenv("LLM_MODEL", _default_model(LLM_PROVIDER)).strip()
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))

    WEATHER_PROVIDER: str = os.getenv("WEATHER_PROVIDER", "open_meteo").strip().lower()
    MAPS_PROVIDER: str = os.getenv("MAPS_PROVIDER", "amap").strip().lower()
    FLIGHT_PROVIDER: str = os.getenv("FLIGHT_PROVIDER", "flyai").strip().lower()
    HOTEL_PROVIDER: str = os.getenv("HOTEL_PROVIDER", "flyai").strip().lower()
    ALLOW_MOCK_FALLBACK: bool = _as_bool(os.getenv("ALLOW_MOCK_FALLBACK", "false"), default=False)

    GOOGLE_MAPS_API_KEY: str = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
    GOOGLE_MAPS_FIELD_MASK: str = os.getenv(
        "GOOGLE_MAPS_FIELD_MASK",
        "places.displayName,places.formattedAddress,places.rating,places.userRatingCount,places.location,places.types",
    ).strip()
    AMAP_API_KEY: str = os.getenv("AMAP_API_KEY", "").strip()
    AMAP_BASE_URL: str = os.getenv("AMAP_BASE_URL", "https://restapi.amap.com").strip()

    BOOKING_API_KEY: str = os.getenv("BOOKING_API_KEY", "").strip()
    BOOKING_BASE_URL: str = os.getenv("BOOKING_BASE_URL", "").strip()

    FLYAI_API_KEY: str = os.getenv("FLYAI_API_KEY", "").strip()
    FLYAI_BASE_URL: str = os.getenv("FLYAI_BASE_URL", "https://flyai.open.fliggy.com").strip()
    FLYAI_MCP_PATH: str = os.getenv("FLYAI_MCP_PATH", "/mcp").strip()
    FLYAI_TTID: str = os.getenv("FLYAI_TTID", "ai2c(sk.clawhub)").strip()
    FLYAI_SIGN_SECRET: str = os.getenv(
        "FLYAI_SIGN_SECRET",
        "XSbdYnucPARDc9knhD8+X6hxdD1Nh6ZGI6Hadg25kBw=",
    ).strip()

    AMADEUS_CLIENT_ID: str = os.getenv("AMADEUS_CLIENT_ID", "").strip()
    AMADEUS_CLIENT_SECRET: str = os.getenv("AMADEUS_CLIENT_SECRET", "").strip()
    AMADEUS_BASE_URL: str = os.getenv("AMADEUS_BASE_URL", "https://test.api.amadeus.com").strip()
    AMADEUS_CURRENCY: str = os.getenv("AMADEUS_CURRENCY", "CNY").strip()

    OPEN_METEO_BASE_URL: str = os.getenv("OPEN_METEO_BASE_URL", "https://api.open-meteo.com/v1").strip()
    OPEN_METEO_GEOCODING_URL: str = os.getenv(
        "OPEN_METEO_GEOCODING_URL",
        "https://geocoding-api.open-meteo.com/v1/search",
    ).strip()

    BUDGET_MAX_RETRIES: int = int(os.getenv("BUDGET_MAX_RETRIES", "3"))
    PARALLEL_TIMEOUT: int = int(os.getenv("PARALLEL_TIMEOUT", "60"))

    API_HOST: str = os.getenv("API_HOST", "0.0.0.0").strip()
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip()


settings = Settings()
