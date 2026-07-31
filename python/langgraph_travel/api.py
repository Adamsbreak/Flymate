from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from langgraph_travel.conversation import ConversationRuntime, SQLiteConversationRepository


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("LANGGRAPH_TRAVEL_DB", ROOT / "data" / "conversations.sqlite3"))
WEB_DEMO = ROOT / "web_demo" / "index.html"


runtime = ConversationRuntime(repository=SQLiteConversationRepository(DB_PATH))

app = FastAPI(title="LangGraph Travel Chat", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    user_id: str = Field(..., min_length=8)
    conversation_id: str | None = None
    goal_id: str | None = None
    intent_type: str = "continue_goal"
    structured: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    goal_id: str
    snapshot_id: str
    turn_id: str
    run_id: str | None = None
    status: str
    final_response: dict[str, Any]
    daily_plan: list[dict[str, Any]]
    budget: dict[str, Any]


@app.get("/")
async def index():
    return FileResponse(WEB_DEMO)


@app.get("/api/health")
async def health():
    return {"status": "ok", "db_path": str(DB_PATH)}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        result = runtime.run(
            req.message,
            user_id=req.user_id,
            conversation_id=req.conversation_id,
            goal_id=req.goal_id,
            intent_type=req.intent_type,
            structured=req.structured,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    state = result.state
    final_response = state.final_response or {}
    run_trace = state.agent_memory.run_traces[-1] if state.agent_memory.run_traces else None
    return ChatResponse(
        answer=_answer_text(final_response, state.active.selected_plan),
        conversation_id=result.conversation.id,
        goal_id=result.goal.id,
        snapshot_id=result.snapshot.id,
        turn_id=result.user_turn.id,
        run_id=run_trace.run_id if run_trace else None,
        status=str(final_response.get("status") or "ready"),
        final_response=final_response,
        daily_plan=list(final_response.get("daily_plan") or state.active.selected_plan.get("daily_plan") or []),
        budget=dict(
            final_response.get("budget")
            or state.active.current_plan.get("budget_state")
            or state.active.selected_plan.get("budget")
            or {}
        ),
    )


def _answer_text(final_response: dict[str, Any], selected_plan: dict[str, Any]) -> str:
    if final_response.get("message"):
        return str(final_response["message"])
    if final_response.get("summary"):
        return str(final_response["summary"])
    critic = final_response.get("critic") or {}
    decision = critic.get("decision")
    if decision:
        return f"规划已生成，Critic 结果：{decision}。"
    if selected_plan:
        return "规划已生成，可以查看右侧行程和预算摘要。"
    return "我收到啦，正在根据你的信息更新旅行规划。"


def start() -> None:
    import uvicorn

    uvicorn.run("langgraph_travel.api:app", host="127.0.0.1", port=8010, reload=False)


if __name__ == "__main__":
    start()
