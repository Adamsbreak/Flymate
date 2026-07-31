from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pytest
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver

from langgraph_travel.state import create_initial_state, create_turn_update
from langgraph_travel.workflow import build_travel_graph


load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _dsn() -> str:
    value = os.getenv("TRAVEL_POSTGRES_DSN", "").strip()
    if not value:
        pytest.skip("TRAVEL_POSTGRES_DSN is not configured")
    return value


def test_postgres_checkpointer_restores_follow_up_turn() -> None:
    thread_id = f"pytest-thread-{uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    with PostgresSaver.from_conn_string(_dsn()) as saver:
        saver.setup()
        graph = build_travel_graph(checkpointer=saver)
        planned = graph.invoke(
            create_initial_state(
                "规划上海三日游",
                {
                    "intent": "full_plan",
                    "constraints": {"destination_city": "上海", "days": 3},
                },
            ),
            config,
        )
        result = graph.invoke(
            create_turn_update("当前方案是什么？", {"intent": "query"}),
            config,
        )

        assert planned["plan"]["status"] == "ready"
        assert result["response"]["kind"] == "query"
        assert result["meta"]["plan_version"] == planned["meta"]["plan_version"]
        assert graph.get_state(config).values["meta"]["goal_id"] == planned["meta"][
            "goal_id"
        ]

    _cleanup_checkpoints(thread_id)


def _cleanup_checkpoints(thread_id: str) -> None:
    import psycopg

    with psycopg.connect(_dsn()) as conn:
        with conn.transaction():
            conn.execute(
                "delete from checkpoint_writes where thread_id = %s", (thread_id,)
            )
            conn.execute(
                "delete from checkpoint_blobs where thread_id = %s", (thread_id,)
            )
            conn.execute(
                "delete from checkpoints where thread_id = %s", (thread_id,)
            )
