from __future__ import annotations

from config.settings import settings


def get_provider_status() -> dict:
    maps_configured = settings.MAPS_PROVIDER == "mock" or (
        settings.MAPS_PROVIDER == "google" and bool(settings.GOOGLE_MAPS_API_KEY)
    ) or (
        settings.MAPS_PROVIDER == "amap" and bool(settings.AMAP_API_KEY)
    )
    flyai_ready = bool(settings.FLYAI_API_KEY and settings.FLYAI_BASE_URL and settings.FLYAI_SIGN_SECRET)

    return {
        "llm": {
            "provider": settings.LLM_PROVIDER,
            "configured": bool(settings.LLM_API_KEY and settings.LLM_BASE_URL and settings.LLM_MODEL),
            "model": settings.LLM_MODEL,
        },
        "weather": {
            "provider": settings.WEATHER_PROVIDER,
            "configured": settings.WEATHER_PROVIDER in {"mock", "open_meteo"},
        },
        "maps": {
            "provider": settings.MAPS_PROVIDER,
            "configured": maps_configured,
            "has_google_key": bool(settings.GOOGLE_MAPS_API_KEY),
            "has_amap_key": bool(settings.AMAP_API_KEY),
        },
        "flights": {
            "provider": settings.FLIGHT_PROVIDER,
            "configured": settings.FLIGHT_PROVIDER == "mock"
            or flyai_ready
            or bool(settings.AMADEUS_CLIENT_ID and settings.AMADEUS_CLIENT_SECRET),
            "flyai_ready": flyai_ready,
            "amadeus_ready": bool(settings.AMADEUS_CLIENT_ID and settings.AMADEUS_CLIENT_SECRET),
        },
        "hotels": {
            "provider": settings.HOTEL_PROVIDER,
            "configured": settings.HOTEL_PROVIDER == "mock"
            or flyai_ready
            or bool(settings.AMADEUS_CLIENT_ID and settings.AMADEUS_CLIENT_SECRET),
            "flyai_ready": flyai_ready,
            "amadeus_ready": bool(settings.AMADEUS_CLIENT_ID and settings.AMADEUS_CLIENT_SECRET),
            "booking_ready": bool(settings.BOOKING_API_KEY and settings.BOOKING_BASE_URL),
        },
        "fallbacks": {
            "allow_mock_fallback": settings.ALLOW_MOCK_FALLBACK,
        },
    }
