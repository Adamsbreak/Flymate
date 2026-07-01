from .schemas import TravelPlanState

__all__ = [
    "ConversationRuntime",
    "InMemoryConversationRepository",
    "LangGraphTravelAgent",
    "SQLiteConversationRepository",
    "TravelPlanState",
    "plan_from_preferences",
    "plan_from_request",
]


def __getattr__(name: str):
    if name in {"ConversationRuntime", "InMemoryConversationRepository", "SQLiteConversationRepository"}:
        from .conversation import ConversationRuntime, InMemoryConversationRepository, SQLiteConversationRepository

        mapping = {
            "ConversationRuntime": ConversationRuntime,
            "InMemoryConversationRepository": InMemoryConversationRepository,
            "SQLiteConversationRepository": SQLiteConversationRepository,
        }
        return mapping[name]
    if name in {"LangGraphTravelAgent", "plan_from_preferences", "plan_from_request"}:
        from .graph import LangGraphTravelAgent, plan_from_preferences, plan_from_request

        mapping = {
            "LangGraphTravelAgent": LangGraphTravelAgent,
            "plan_from_preferences": plan_from_preferences,
            "plan_from_request": plan_from_request,
        }
        return mapping[name]
    raise AttributeError(f"module 'langgraph_travel' has no attribute {name!r}")
