"""
FastAPI service layer for GeoRoute Agent.

Endpoints:
    POST /plan          — Full route planning from natural language input
    POST /feedback      — Multi-turn dialogue feedback
    GET  /session/{id}  — Retrieve session state
    DELETE /session/{id} — Clear session memory
"""

import logging
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from georoute_agent.graph.graph_builder import route_agent
from georoute_agent.memory.short_term import (
    get_dialogue_history,
    get_session_prefs,
    clear_session,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="GeoRoute Agent API",
    description="基于模糊语义识别的智能自驾路线规划系统",
    version="1.0.0",
)


# ============================================================
# Request / Response Models
# ============================================================

class PlanRequest(BaseModel):
    """Request body for /plan endpoint."""
    user_input: str = Field(
        ...,
        description="自然语言路线需求",
        examples=["周末带娃自驾，要有草坪和厕所，最好不堵车"],
    )
    session_id: Optional[str] = Field(
        default=None,
        description="会话ID，不传则自动生成",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="用户ID，用于长期记忆",
    )


class FeedbackRequest(BaseModel):
    """Request body for /feedback endpoint."""
    user_input: str = Field(
        ...,
        description="用户反馈文本",
        examples=["太远了", "换安静的路线"],
    )
    session_id: str = Field(
        ...,
        description="必须指定会话ID",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="用户ID",
    )


class CandidateRouteResponse(BaseModel):
    route_id: int
    name: str
    description: str
    estimated_distance_km: float
    estimated_duration_min: float
    congestion_risk: float
    constraints_met: list[str]
    constraints_missed: list[str]
    highlights: list[str]
    waypoints: list[dict]


class PlanResponse(BaseModel):
    """Response body for /plan and /feedback."""
    session_id: str
    natural_response: str
    best_score: float
    best_reason: str
    candidate_routes: list[dict]
    has_feedback: bool
    generated_at: str


class SessionStateResponse(BaseModel):
    session_id: str
    preferences: dict
    dialogue_history: list[dict]
    dialogue_turns: int


class HealthResponse(BaseModel):
    status: str
    version: str


# ============================================================
# Endpoints
# ============================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok", version="1.0.0")


@app.post("/plan", response_model=PlanResponse)
async def plan_route(request: PlanRequest):
    """
    Plan a route from natural language input.

    This is the main endpoint. It runs the full 7-agent pipeline:
    Intent Parse → Parallel Tools → Route Plan → Reflect → Output.

    Returns 3 candidate routes with scores, constraints analysis,
    and a natural language summary.
    """
    session_id = request.session_id or str(uuid.uuid4())[:8]

    logger.info(
        "POST /plan: session=%s input=%s",
        session_id, request.user_input[:100],
    )

    try:
        result = route_agent.plan(
            user_input=request.user_input,
            session_id=session_id,
            user_id=request.user_id,
        )
    except Exception as e:
        logger.error("Route planning failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"路线规划失败: {str(e)}",
        )

    return PlanResponse(
        session_id=session_id,
        natural_response=result.get("natural_response", ""),
        best_score=result.get("best_score", 0.0),
        best_reason=result.get("best_reason", ""),
        candidate_routes=result.get("candidate_routes", []),
        has_feedback=result.get("has_feedback", False),
        generated_at=result.get("generated_at", ""),
    )


@app.post("/feedback", response_model=PlanResponse)
async def process_feedback(request: FeedbackRequest):
    """
    Process user feedback for multi-turn dialogue.

    Handles trigger phrases:
    - "太远了" → reduce max distance
    - "换安静的" → add quiet preference
    - "重新规划" → restart planning
    """
    logger.info(
        "POST /feedback: session=%s feedback=%s",
        request.session_id, request.user_input[:100],
    )

    try:
        result = route_agent.feedback(
            user_input=request.user_input,
            session_id=request.session_id,
            user_id=request.user_id,
        )
    except Exception as e:
        logger.error("Feedback processing failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"反馈处理失败: {str(e)}",
        )

    return PlanResponse(
        session_id=request.session_id,
        natural_response=result.get("natural_response", ""),
        best_score=result.get("best_score", 0.0),
        best_reason=result.get("best_reason", ""),
        candidate_routes=result.get("candidate_routes", []),
        has_feedback=result.get("has_feedback", False),
        generated_at=result.get("generated_at", ""),
    )


@app.get("/session/{session_id}", response_model=SessionStateResponse)
async def get_session_state(session_id: str):
    """
    Get the current state of a session.

    Returns stored preferences and dialogue history.
    """
    prefs = get_session_prefs(session_id)
    history = get_dialogue_history(session_id)

    return SessionStateResponse(
        session_id=session_id,
        preferences=prefs,
        dialogue_history=history,
        dialogue_turns=len(history),
    )


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """
    Clear all session data (preferences + dialogue history).

    Equivalent to user saying "忽略我之前说的偏好".
    """
    clear_session(session_id)
    logger.info("Session cleared: %s", session_id)
    return {
        "session_id": session_id,
        "status": "cleared",
        "message": "会话数据已清除",
    }


# ============================================================
# Startup
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "georoute_agent.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
