from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

from langgraph_travel.preferences import (
    PreferenceEvidence,
    build_preference_service_from_env,
)
from langgraph_travel.state import create_initial_state
from langgraph_travel.workflow import AgentRunners, build_travel_graph, default_runners
from langgraph_travel.workflow.runners import domestic_runners


def main() -> None:
    python_root = Path(__file__).resolve().parents[1]
    load_dotenv(python_root / ".env")
    load_dotenv(python_root / ".env.local", override=False)
    user_id = os.getenv("TRAVEL_DEMO_USER_ID", "preference-demo-user")
    brand = os.getenv("TRAVEL_DEMO_HOTEL_BRAND", "全季")
    service = build_preference_service_from_env(allow_in_memory_fallback=True)
    service.record(
        PreferenceEvidence(
            event_id=f"demo:{user_id}:hotel-brand:{brand}",
            user_id=user_id,
            preference_key="hotel.brand",
            preference_value=brand,
            evidence_type="explicit_long_term",
            classifier_confidence=0.95,
            goal_id="preference-seed",
        )
    )

    placeholders = default_runners()
    real = domestic_runners()
    runners = AgentRunners(
        flight=placeholders.flight,
        hotel=real.hotel,
        itinerary=placeholders.itinerary,
        critic=placeholders.critic,
    )
    graph = build_travel_graph(runners=runners, preference_service=service)
    state = create_initial_state(
        "规划一次上海旅行，没有额外指定酒店品牌",
        {
            "intent": "full_plan",
            "strategy": "poi_first",
            "trip_context": {"purpose": "personal"},
            "constraints": {
                "departure_city": "北京",
                "destination_city": "上海",
                "start_date": "2026-08-15",
                "end_date": "2026-08-18",
                "people_count": 1,
                "budget_total": 8000,
                "days": 3,
            },
        },
        user_id=user_id,
    )
    result = graph.invoke(state)
    print(
        json.dumps(
            {
                "user_id": user_id,
                "preference_source": result["preference_memory"]["source"],
                "profile_version": result["requirements"][
                    "preference_snapshot_version"
                ],
                "effective_hotel_preferences": result["requirements"][
                    "effective_preferences"
                ].get("hotel_requirement"),
                "hotel_provider_result": result["hotel"]["data"].get(
                    "provider_result"
                ),
                "hotel_status": result["hotel"]["status"],
                "hotel_candidates": len(
                    result["hotel"]["data"].get("candidates") or []
                ),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
