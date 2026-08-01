from __future__ import annotations

from langgraph_travel.agents.itinerary_agent import ItineraryAgent


class CapturingItineraryAdapter:
    def __init__(self) -> None:
        self.kwargs = None

    def generate_itinerary(self, **kwargs):
        self.kwargs = kwargs
        return {"daily_plan": [], "raw": {}}


def test_itinerary_preferences_affect_retrieval_and_composition() -> None:
    adapter = CapturingItineraryAdapter()
    agent = ItineraryAgent(adapter=adapter)

    agent.run(
        {
            "constraints": {
                "destination_city": "长春",
                "days": 3,
                "people_count": 1,
            },
            "preferences": {
                "interests": ["历史"],
                "itinerary_requirement": {
                    "environment": "indoor",
                    "mobility_mode": "walking",
                    "walking_tolerance": "low",
                },
            },
            "flight_summary": {},
            "hotel_summary": {},
            "task": {},
        }
    )

    assert adapter.kwargs is not None
    assert adapter.kwargs["pace"] == "轻松"
    assert {"历史", "室内景点", "博物馆", "美术馆", "城市漫步"}.issubset(
        set(adapter.kwargs["interests"])
    )
    assert adapter.kwargs["preferences"]["compact_route"] is True
    assert "长距离步行" in adapter.kwargs["preferences"]["avoid"]


def test_itinerary_finalize_receives_selected_flight_and_hotel_times() -> None:
    adapter = CapturingItineraryAdapter()
    agent = ItineraryAgent(adapter=adapter)

    agent.run(
        {
            "constraints": {"destination_city": "长春", "days": 3},
            "preferences": {},
            "flight_summary": {
                "selected_candidate_id": "flight_002",
                "candidates": [
                    {
                        "candidate_id": "flight_002",
                        "outbound": {"arrival_time": "2026-08-03T09:00:00"},
                        "return": {"departure_time": "2026-08-05T18:00:00"},
                    }
                ],
            },
            "hotel_summary": {
                "recommended_area": "人民广场",
                "hotel_anchor": {"latitude": 43.89, "longitude": 125.32},
            },
            "task": {},
        }
    )

    assert adapter.kwargs["arrival_time"] == "2026-08-03T09:00:00"
    assert adapter.kwargs["return_time"] == "2026-08-05T18:00:00"
    assert adapter.kwargs["hotel_area"] == "人民广场"
    assert adapter.kwargs["preferences"]["hotel_anchor"] == {
        "latitude": 43.89,
        "longitude": 125.32,
    }
