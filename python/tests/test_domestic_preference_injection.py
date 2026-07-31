from __future__ import annotations

from langgraph_travel.agents.hotel_agent import HotelAgent
from langgraph_travel.state import create_initial_state
from langgraph_travel.workflow import domestic_runners


class CapturingHotelAdapter:
    def __init__(self) -> None:
        self.preferences = None

    def search_hotels(self, **kwargs):
        self.preferences = kwargs["preferences"]
        return {
            "hotels": [],
            "provider_result": {"status": "degraded"},
        }


def test_effective_preferences_reach_domestic_hotel_adapter() -> None:
    adapter = CapturingHotelAdapter()
    runners = domestic_runners(hotel_agent=HotelAgent(adapter=adapter))
    state = create_initial_state(
        structured={"constraints": {"destination_city": "上海"}}
    )
    state["requirements"]["constraints"] = {"destination_city": "上海"}
    state["requirements"]["effective_preferences"] = {
        "hotel_requirement": {
            "api_search": {"keywords": ["全季"]},
            "filters": {"brand_aliases": ["全季"], "require_brand_match": False},
        }
    }

    result = runners.hotel(state, "search")

    assert result["status"] == "ready"
    assert adapter.preferences["hotel_requirement"]["api_search"]["keywords"] == [
        "全季"
    ]
