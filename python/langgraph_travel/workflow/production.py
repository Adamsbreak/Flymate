from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

from langgraph_travel.preferences import (
    LLMTurnInterpreter,
    build_preference_service_from_env,
)

from .graph import build_travel_graph
from .runners import domestic_runners


@contextmanager
def production_graph_from_env(*, setup_checkpointer: bool = False):
    """Build the V3 graph with PostgreSQL checkpoints and preference memory.

    The checkpointer and preference tables may share one PostgreSQL database, but
    they remain separate schemas/contracts. Redis is only a cache.
    """

    python_root = Path(__file__).resolve().parents[2]
    load_dotenv(python_root / ".env")
    load_dotenv(python_root / ".env.local", override=False)
    dsn = os.getenv("TRAVEL_POSTGRES_DSN", "").strip()
    if not dsn:
        raise RuntimeError("TRAVEL_POSTGRES_DSN is required")

    from langgraph.checkpoint.postgres import PostgresSaver

    preference_service = build_preference_service_from_env()
    with PostgresSaver.from_conn_string(dsn) as checkpointer:
        if setup_checkpointer:
            checkpointer.setup()
        yield build_travel_graph(
            runners=domestic_runners(),
            checkpointer=checkpointer,
            preference_service=preference_service,
            turn_interpreter=LLMTurnInterpreter(),
        )
