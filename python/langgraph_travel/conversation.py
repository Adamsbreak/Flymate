from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from langgraph_travel.graph import LangGraphTravelAgent
from langgraph_travel.schemas import RoundMemory, RunTrace, TravelPlanState


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Conversation(BaseModel):
    id: str = Field(default_factory=lambda: f"conv_{uuid4().hex[:12]}")
    user_id: str
    title: str | None = None
    active_goal_id: str | None = None
    status: str = "active"
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)


class ConversationTurn(BaseModel):
    id: str = Field(default_factory=lambda: f"turn_{uuid4().hex[:12]}")
    conversation_id: str
    goal_id: str | None = None
    role: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_now)


class Goal(BaseModel):
    id: str = Field(default_factory=lambda: f"goal_{uuid4().hex[:12]}")
    conversation_id: str
    user_id: str
    goal_type: str = "travel_plan"
    title: str | None = None
    status: str = "active"
    latest_snapshot_id: str | None = None
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)


class GoalStateSnapshot(BaseModel):
    id: str = Field(default_factory=lambda: f"snap_{uuid4().hex[:12]}")
    conversation_id: str
    goal_id: str
    state_version: int
    state_json: dict[str, Any]
    trigger_turn_id: str | None = None
    created_at: str = Field(default_factory=_now)

    def to_state(self) -> TravelPlanState:
        return TravelPlanState.model_validate(self.state_json)


class ConversationRepository(Protocol):
    def save_conversation(self, conversation: Conversation) -> Conversation: ...
    def get_conversation(self, conversation_id: str) -> Conversation | None: ...
    def save_turn(self, turn: ConversationTurn) -> ConversationTurn: ...
    def save_goal(self, goal: Goal) -> Goal: ...
    def get_goal(self, goal_id: str) -> Goal | None: ...
    def list_goals(self, conversation_id: str) -> list[Goal]: ...
    def save_snapshot(self, snapshot: GoalStateSnapshot) -> GoalStateSnapshot: ...
    def get_snapshot(self, snapshot_id: str) -> GoalStateSnapshot | None: ...


class InMemoryConversationRepository:
    def __init__(self) -> None:
        self.conversations: dict[str, Conversation] = {}
        self.turns: dict[str, ConversationTurn] = {}
        self.goals: dict[str, Goal] = {}
        self.snapshots: dict[str, GoalStateSnapshot] = {}

    def save_conversation(self, conversation: Conversation) -> Conversation:
        conversation.updated_at = _now()
        self.conversations[conversation.id] = conversation.model_copy(deep=True)
        return conversation.model_copy(deep=True)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        item = self.conversations.get(conversation_id)
        return item.model_copy(deep=True) if item else None

    def save_turn(self, turn: ConversationTurn) -> ConversationTurn:
        self.turns[turn.id] = turn.model_copy(deep=True)
        return turn.model_copy(deep=True)

    def save_goal(self, goal: Goal) -> Goal:
        goal.updated_at = _now()
        self.goals[goal.id] = goal.model_copy(deep=True)
        return goal.model_copy(deep=True)

    def get_goal(self, goal_id: str) -> Goal | None:
        item = self.goals.get(goal_id)
        return item.model_copy(deep=True) if item else None

    def list_goals(self, conversation_id: str) -> list[Goal]:
        return [
            goal.model_copy(deep=True)
            for goal in self.goals.values()
            if goal.conversation_id == conversation_id
        ]

    def save_snapshot(self, snapshot: GoalStateSnapshot) -> GoalStateSnapshot:
        self.snapshots[snapshot.id] = snapshot.model_copy(deep=True)
        return snapshot.model_copy(deep=True)

    def get_snapshot(self, snapshot_id: str) -> GoalStateSnapshot | None:
        item = self.snapshots.get(snapshot_id)
        return item.model_copy(deep=True) if item else None


class SQLiteConversationRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def save_conversation(self, conversation: Conversation) -> Conversation:
        conversation.updated_at = _now()
        with self._connect() as conn:
            conn.execute(
                """
                insert into conversations (id, user_id, title, active_goal_id, status, created_at, updated_at)
                values (?, ?, ?, ?, ?, ?, ?)
                on conflict(id) do update set
                  user_id=excluded.user_id,
                  title=excluded.title,
                  active_goal_id=excluded.active_goal_id,
                  status=excluded.status,
                  updated_at=excluded.updated_at
                """,
                (
                    conversation.id,
                    conversation.user_id,
                    conversation.title,
                    conversation.active_goal_id,
                    conversation.status,
                    conversation.created_at,
                    conversation.updated_at,
                ),
            )
        return conversation.model_copy(deep=True)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._connect() as conn:
            row = conn.execute("select * from conversations where id = ?", (conversation_id,)).fetchone()
        return Conversation(**dict(row)) if row else None

    def save_turn(self, turn: ConversationTurn) -> ConversationTurn:
        with self._connect() as conn:
            conn.execute(
                """
                insert into conversation_turns (id, conversation_id, goal_id, role, content, metadata_json, created_at)
                values (?, ?, ?, ?, ?, ?, ?)
                on conflict(id) do update set
                  conversation_id=excluded.conversation_id,
                  goal_id=excluded.goal_id,
                  role=excluded.role,
                  content=excluded.content,
                  metadata_json=excluded.metadata_json
                """,
                (
                    turn.id,
                    turn.conversation_id,
                    turn.goal_id,
                    turn.role,
                    turn.content,
                    json.dumps(turn.metadata, ensure_ascii=False),
                    turn.created_at,
                ),
            )
        return turn.model_copy(deep=True)

    def save_goal(self, goal: Goal) -> Goal:
        goal.updated_at = _now()
        with self._connect() as conn:
            conn.execute(
                """
                insert into goals (id, conversation_id, user_id, goal_type, title, status, latest_snapshot_id, created_at, updated_at)
                values (?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(id) do update set
                  conversation_id=excluded.conversation_id,
                  user_id=excluded.user_id,
                  goal_type=excluded.goal_type,
                  title=excluded.title,
                  status=excluded.status,
                  latest_snapshot_id=excluded.latest_snapshot_id,
                  updated_at=excluded.updated_at
                """,
                (
                    goal.id,
                    goal.conversation_id,
                    goal.user_id,
                    goal.goal_type,
                    goal.title,
                    goal.status,
                    goal.latest_snapshot_id,
                    goal.created_at,
                    goal.updated_at,
                ),
            )
        return goal.model_copy(deep=True)

    def get_goal(self, goal_id: str) -> Goal | None:
        with self._connect() as conn:
            row = conn.execute("select * from goals where id = ?", (goal_id,)).fetchone()
        return Goal(**dict(row)) if row else None

    def list_goals(self, conversation_id: str) -> list[Goal]:
        with self._connect() as conn:
            rows = conn.execute(
                "select * from goals where conversation_id = ? order by created_at",
                (conversation_id,),
            ).fetchall()
        return [Goal(**dict(row)) for row in rows]

    def save_snapshot(self, snapshot: GoalStateSnapshot) -> GoalStateSnapshot:
        with self._connect() as conn:
            conn.execute(
                """
                insert into goal_state_snapshots
                  (id, conversation_id, goal_id, state_version, state_json, trigger_turn_id, created_at)
                values (?, ?, ?, ?, ?, ?, ?)
                on conflict(id) do update set
                  state_version=excluded.state_version,
                  state_json=excluded.state_json,
                  trigger_turn_id=excluded.trigger_turn_id
                """,
                (
                    snapshot.id,
                    snapshot.conversation_id,
                    snapshot.goal_id,
                    snapshot.state_version,
                    json.dumps(snapshot.state_json, ensure_ascii=False),
                    snapshot.trigger_turn_id,
                    snapshot.created_at,
                ),
            )
        return snapshot.model_copy(deep=True)

    def get_snapshot(self, snapshot_id: str) -> GoalStateSnapshot | None:
        with self._connect() as conn:
            row = conn.execute("select * from goal_state_snapshots where id = ?", (snapshot_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        data["state_json"] = json.loads(data["state_json"])
        return GoalStateSnapshot(**data)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("pragma foreign_keys = on")
        return conn

    def _init_schema(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                create table if not exists conversations (
                  id text primary key,
                  user_id text not null,
                  title text,
                  active_goal_id text,
                  status text not null,
                  created_at text not null,
                  updated_at text not null
                );

                create table if not exists conversation_turns (
                  id text primary key,
                  conversation_id text not null references conversations(id),
                  goal_id text,
                  role text not null,
                  content text not null,
                  metadata_json text not null,
                  created_at text not null
                );

                create table if not exists goals (
                  id text primary key,
                  conversation_id text not null references conversations(id),
                  user_id text not null,
                  goal_type text not null,
                  title text,
                  status text not null,
                  latest_snapshot_id text,
                  created_at text not null,
                  updated_at text not null
                );

                create table if not exists goal_state_snapshots (
                  id text primary key,
                  conversation_id text not null references conversations(id),
                  goal_id text not null references goals(id),
                  state_version integer not null,
                  state_json text not null,
                  trigger_turn_id text references conversation_turns(id),
                  created_at text not null
                );
                """
            )


class ConversationRunResult(BaseModel):
    conversation: Conversation
    goal: Goal
    user_turn: ConversationTurn
    assistant_turn: ConversationTurn
    snapshot: GoalStateSnapshot
    state: TravelPlanState


class ConversationRuntime:
    def __init__(
        self,
        agent: LangGraphTravelAgent | None = None,
        repository: ConversationRepository | None = None,
    ) -> None:
        self.agent = agent or LangGraphTravelAgent()
        self.repository = repository or InMemoryConversationRepository()

    def run(
        self,
        message: str,
        *,
        user_id: str = "user_001",
        conversation_id: str | None = None,
        goal_id: str | None = None,
        structured: dict[str, Any] | None = None,
        intent_type: str = "continue_goal",
    ) -> ConversationRunResult:
        conversation = self._load_or_create_conversation(user_id, conversation_id)
        goal = self._load_or_create_goal(conversation, user_id, goal_id, intent_type)
        conversation.active_goal_id = goal.id
        conversation = self.repository.save_conversation(conversation)

        user_turn = self.repository.save_turn(
            ConversationTurn(
                conversation_id=conversation.id,
                goal_id=goal.id,
                role="user",
                content=message,
                metadata={"intent_type": intent_type},
            )
        )
        existing_state = self._latest_state(goal)
        run_trace = RunTrace(
            conversation_id=conversation.id,
            goal_id=goal.id,
            turn_id=user_turn.id,
            input_message=message,
            intent_type=intent_type,
        )

        state = self.agent.run(message=message, structured=structured or {}, existing_state=existing_state)
        state = state.model_copy(deep=True)
        run_trace.ended_at = _now()
        run_trace.status = "completed"
        run_trace.affected_agents = list(state.parsed_event.affected_agents) if state.parsed_event else []
        state.agent_memory.run_traces.append(run_trace)
        state.agent_memory.round_memories.append(
            RoundMemory(
                run_id=run_trace.run_id,
                round_type="revision" if state.revision_round else "initial_plan",
                revision_round=state.revision_round,
                agent_order=[output.agent for output in state.working.agent_outputs[-4:]],
                parallel_agents=["flight", "hotel"],
            )
        )
        state.touch()

        assistant_turn = self.repository.save_turn(
            ConversationTurn(
                conversation_id=conversation.id,
                goal_id=goal.id,
                role="assistant",
                content=self._assistant_content(state),
                metadata={"run_id": run_trace.run_id},
            )
        )
        snapshot = self.repository.save_snapshot(
            GoalStateSnapshot(
                conversation_id=conversation.id,
                goal_id=goal.id,
                state_version=self._next_state_version(goal),
                state_json=state.model_dump(mode="json"),
                trigger_turn_id=user_turn.id,
            )
        )
        goal.latest_snapshot_id = snapshot.id
        goal = self.repository.save_goal(goal)
        return ConversationRunResult(
            conversation=conversation,
            goal=goal,
            user_turn=user_turn,
            assistant_turn=assistant_turn,
            snapshot=snapshot,
            state=state,
        )

    def _load_or_create_conversation(self, user_id: str, conversation_id: str | None) -> Conversation:
        if conversation_id:
            conversation = self.repository.get_conversation(conversation_id)
            if conversation:
                if conversation.user_id != user_id:
                    raise PermissionError("conversation does not belong to this user")
                return conversation
        return self.repository.save_conversation(Conversation(user_id=user_id))

    def _load_or_create_goal(
        self,
        conversation: Conversation,
        user_id: str,
        goal_id: str | None,
        intent_type: str,
    ) -> Goal:
        if goal_id:
            goal = self.repository.get_goal(goal_id)
            if goal:
                if goal.user_id != user_id:
                    raise PermissionError("goal does not belong to this user")
                return goal
        if intent_type != "new_goal" and conversation.active_goal_id:
            goal = self.repository.get_goal(conversation.active_goal_id)
            if goal:
                return goal
        return self.repository.save_goal(Goal(conversation_id=conversation.id, user_id=user_id))

    def _latest_state(self, goal: Goal) -> TravelPlanState | None:
        if not goal.latest_snapshot_id:
            return None
        snapshot = self.repository.get_snapshot(goal.latest_snapshot_id)
        return snapshot.to_state() if snapshot else None

    def _next_state_version(self, goal: Goal) -> int:
        state = self._latest_state(goal)
        return (state.meta.state_version + 1) if state else 1

    @staticmethod
    def _assistant_content(state: TravelPlanState) -> str:
        response = state.final_response or {}
        if response.get("status"):
            return str(response.get("status"))
        return state.active.selected_plan.get("summary") or "travel plan updated"
