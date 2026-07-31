from __future__ import annotations

from typing import Any

from langgraph_travel.conversation import (
    ConversationRuntime,
    InMemoryConversationRepository,
    SQLiteConversationRepository,
)
from langgraph_travel.schemas import ParsedEvent, TravelPlanState


class FakeTravelAgent:
    def run(
        self,
        message: str = "",
        structured: dict[str, Any] | None = None,
        existing_state: TravelPlanState | None = None,
    ) -> TravelPlanState:
        state = existing_state.model_copy(deep=True) if existing_state else TravelPlanState()
        state.parsed_event = ParsedEvent(
            event_type="new_trip_request" if existing_state is None else "constraint_update",
            raw_message=message,
            affected_agents=["itinerary"],
        )
        state.active.current_plan["turn_messages"] = [
            *state.active.current_plan.get("turn_messages", []),
            message,
        ]
        state.final_response = {"status": "ready", "message": message}
        state.meta.state_version += 1
        state.touch()
        return state


def test_runtime_creates_conversation_goal_turns_and_snapshot() -> None:
    repo = InMemoryConversationRepository()
    runtime = ConversationRuntime(agent=FakeTravelAgent(), repository=repo)

    result = runtime.run("规划成都三日游", user_id="u1")

    assert result.conversation.id in repo.conversations
    assert result.goal.id in repo.goals
    assert result.user_turn.role == "user"
    assert result.assistant_turn.role == "assistant"
    assert result.snapshot.to_state().active.current_plan["turn_messages"] == ["规划成都三日游"]
    assert result.state.agent_memory.run_traces[-1].conversation_id == result.conversation.id
    assert result.state.agent_memory.run_traces[-1].goal_id == result.goal.id
    assert result.state.agent_memory.run_traces[-1].turn_id == result.user_turn.id
    assert result.state.agent_memory.run_traces[-1].status == "completed"


def test_runtime_reuses_latest_snapshot_for_same_goal() -> None:
    repo = InMemoryConversationRepository()
    runtime = ConversationRuntime(agent=FakeTravelAgent(), repository=repo)

    first = runtime.run("规划成都三日游", user_id="u1")
    second = runtime.run("第二天轻松一点", user_id="u1", conversation_id=first.conversation.id)

    assert second.conversation.id == first.conversation.id
    assert second.goal.id == first.goal.id
    assert second.state.active.current_plan["turn_messages"] == ["规划成都三日游", "第二天轻松一点"]
    assert len(second.state.agent_memory.run_traces) == 2
    assert repo.get_goal(second.goal.id).latest_snapshot_id == second.snapshot.id


def test_runtime_new_goal_does_not_pollute_previous_goal() -> None:
    repo = InMemoryConversationRepository()
    runtime = ConversationRuntime(agent=FakeTravelAgent(), repository=repo)

    first = runtime.run("规划成都三日游", user_id="u1")
    second = runtime.run(
        "另外规划一个广州周末游",
        user_id="u1",
        conversation_id=first.conversation.id,
        intent_type="new_goal",
    )

    assert second.conversation.id == first.conversation.id
    assert second.goal.id != first.goal.id
    assert second.state.active.current_plan["turn_messages"] == ["另外规划一个广州周末游"]
    assert repo.get_snapshot(first.snapshot.id).to_state().active.current_plan["turn_messages"] == ["规划成都三日游"]
    assert repo.get_conversation(first.conversation.id).active_goal_id == second.goal.id


def test_sqlite_repository_persists_latest_snapshot_across_runtime_instances(tmp_path) -> None:
    db_path = tmp_path / "conversation.db"
    first_runtime = ConversationRuntime(
        agent=FakeTravelAgent(),
        repository=SQLiteConversationRepository(db_path),
    )

    first = first_runtime.run("规划成都三日游", user_id="u1")

    second_runtime = ConversationRuntime(
        agent=FakeTravelAgent(),
        repository=SQLiteConversationRepository(db_path),
    )
    second = second_runtime.run(
        "第二天轻松一点",
        user_id="u1",
        conversation_id=first.conversation.id,
    )

    assert second.conversation.id == first.conversation.id
    assert second.goal.id == first.goal.id
    assert second.state.active.current_plan["turn_messages"] == ["规划成都三日游", "第二天轻松一点"]
    assert len(second.state.agent_memory.run_traces) == 2
    assert second_runtime.repository.get_goal(second.goal.id).latest_snapshot_id == second.snapshot.id


def test_conversation_cannot_be_reused_by_another_user() -> None:
    repo = InMemoryConversationRepository()
    runtime = ConversationRuntime(agent=FakeTravelAgent(), repository=repo)
    first = runtime.run("规划成都三日游", user_id="user-one")

    try:
        runtime.run(
            "读取其他用户的规划",
            user_id="user-two",
            conversation_id=first.conversation.id,
        )
    except PermissionError:
        pass
    else:
        raise AssertionError("cross-user conversation access was not rejected")
