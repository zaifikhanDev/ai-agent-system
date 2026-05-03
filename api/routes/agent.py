"""
api/routes/agent.py
────────────────────
AI Agent endpoints:
  POST /api/v1/agent/input    → store user message, return session
  POST /api/v1/agent/process  → run full chat + workflow routing
  GET  /api/v1/agent/output   → retrieve session history
  DELETE /api/v1/agent/session/{id} → clear session
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field

from agent.core import agent
from agent.memory import memory_manager
from automation.engine import AutomationEngine, WorkflowType, automation_engine

router = APIRouter(prefix="/api/v1/agent", tags=["AI Agent"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class InputRequest(BaseModel):
    user_input: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    system_prompt: Optional[str] = None


class ProcessRequest(BaseModel):
    user_input: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    force_workflow: Optional[WorkflowType] = None


class AgentResponse(BaseModel):
    response: str
    session_id: str
    workflow: dict
    tokens: dict


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/input", summary="Store user input and return session ID")
async def receive_input(req: InputRequest):
    """
    Step 1 of the pipeline.
    Accepts user text, stores it in session memory, returns the session ID.
    """
    session_id = req.session_id
    msg = memory_manager.add_user_message(
        session_id or "new", req.user_input
    )
    # If no session_id provided, one was auto-created
    sess = memory_manager.get(msg.role)  # just to get session
    # Actually retrieve actual session
    import uuid
    if not req.session_id:
        session_id = str(uuid.uuid4())
        memory_manager.add_user_message(session_id, req.user_input)
    else:
        session_id = req.session_id
        memory_manager.add_user_message(session_id, req.user_input)

    return {
        "status": "received",
        "session_id": session_id,
        "message_stored": True,
    }


@router.post("/process", response_model=AgentResponse, summary="Process input through AI agent")
async def process_input(req: ProcessRequest):
    """
    Step 2 of the pipeline.
    Sends user input (+ conversation history) to the LLM and returns a response.
    Optionally routes to a specific automation workflow.
    """
    if req.force_workflow and req.force_workflow != WorkflowType.GENERAL_CHAT:
        result = await automation_engine.run(
            workflow=req.force_workflow,
            context={"user_input": req.user_input},
            session_id=req.session_id,
        )
        return {
            "response": str(result.get("result", {}).get("response", result)),
            "session_id": req.session_id or "auto",
            "workflow": {"workflow": req.force_workflow, "forced": True},
            "tokens": {},
        }

    result = await agent.chat(
        user_input=req.user_input,
        session_id=req.session_id,
    )
    return result


@router.get("/output", summary="Retrieve conversation history for a session")
async def get_output(session_id: str = Query(..., description="Session ID")):
    """Step 3 — retrieve the full conversation history."""
    history = memory_manager.get_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    return {
        "session_id": session_id,
        "message_count": len(history),
        "history": history,
    }


@router.delete("/session/{session_id}", summary="Clear a conversation session")
async def clear_session(session_id: str):
    deleted = memory_manager.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "cleared", "session_id": session_id}


@router.get("/sessions", summary="List all active sessions")
async def list_sessions():
    return {"sessions": memory_manager.active_sessions()}