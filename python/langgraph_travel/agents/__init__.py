__all__ = ["ContextParser", "FlightAgent", "HotelAgent", "ItineraryAgent", "CriticAgent"]


def __getattr__(name: str):
    if name == "ContextParser":
        from .context_parser import ContextParser

        return ContextParser
    if name == "CriticAgent":
        from .critic_agent import CriticAgent

        return CriticAgent
    if name == "FlightAgent":
        from .flight_agent import FlightAgent

        return FlightAgent
    if name == "HotelAgent":
        from .hotel_agent import HotelAgent

        return HotelAgent
    if name == "ItineraryAgent":
        from .itinerary_agent import ItineraryAgent

        return ItineraryAgent
    raise AttributeError(f"module 'langgraph_travel.agents' has no attribute {name!r}")
