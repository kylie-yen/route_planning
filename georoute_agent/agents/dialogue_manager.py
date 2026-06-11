"""
Agent 7 · 对话管理 (Dialogue Manager)

Responsibilities:
    1. Format route results into human-readable natural language output
    2. Parse user feedback and detect preference changes
    3. Write to short-term memory (Redis) and long-term memory (PostgreSQL)

Handles multi-turn dialogue trigger words:
    "太远了" → reduce max_distance by 20%
    "换安静的" → add quiet soft preference
    "重新规划" → clear candidate_routes and restart
"""

import json
import logging
from datetime import datetime
from typing import Any

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState
from georoute_agent.memory.short_term import (
    get_session_prefs,
    set_session_prefs,
    append_dialogue,
)
from georoute_agent.memory.long_term import (
    update_user_profile,
    save_route,
)
from georoute_agent.prompts.dialogue_manager import (
    build_dialogue_manager_messages,
    rule_based_feedback_detect,
)

logger = logging.getLogger(__name__)


def _call_llm(messages: list[dict]) -> dict:
    """Call LLM for response generation and feedback analysis."""
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=config.llm_model,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            temperature=0.5,
            max_tokens=1000,
        )
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        content = content.strip()

        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        return json.loads(content)
    except Exception as e:
        logger.warning("LLM dialogue manager failed: %s. Using rule-based.", e)
        raise


def _format_routes_naturally(candidate_routes: list[dict], score: float, reason: str) -> str:
    """
    Rule-based natural language formatting of route results.
    Used as fallback when LLM is unavailable.
    """
    if not candidate_routes:
        return "抱歉，未能找到合适的路线。请尝试调整您的需求。"

    lines = ["## 🚗 路线规划结果\n"]
    lines.append(f"**综合评分**: {score:.2f} — {reason}\n")

    for i, route in enumerate(candidate_routes, 1):
        emoji = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, "📍")
        lines.append(
            f"### {emoji} 路线{i}: {route.get('name', '路线' + str(i))}"
        )
        lines.append(f"- **描述**: {route.get('description', '无')}")
        lines.append(f"- **预计距离**: {route.get('estimated_distance_km', '?')} km")
        lines.append(f"- **预计耗时**: {route.get('estimated_duration_min', '?')} 分钟")
        lines.append(f"- **拥堵风险**: {route.get('congestion_risk', 0)*100:.0f}%")

        met = route.get("constraints_met", [])
        missed = route.get("constraints_missed", [])
        if met:
            lines.append(f"- ✅ 满足约束: {', '.join(met)}")
        if missed:
            lines.append(f"- ❌ 未满足: {', '.join(missed)}")

        highlights = route.get("highlights", [])
        if highlights:
            lines.append(f"- 🌟 亮点: {', '.join(highlights)}")

        lines.append("")  # Empty line between routes

    return "\n".join(lines)


def _apply_feedback_to_constraints(
    feedback: dict,
    current_constraints: dict,
) -> dict:
    """
    Apply user feedback changes to current constraints.

    Args:
        feedback: Detected feedback from dialogue manager.
        current_constraints: Current constraint dict.

    Returns:
        Updated constraints dict.
    """
    changes = feedback.get("preference_changes", {})

    # Handle distance reduction
    factor = changes.get("max_distance_factor")
    if factor:
        current_constraints["max_distance_factor"] = factor
        current_constraints.setdefault("soft_prefs", []).append(
            {"type": "distance", "direction": "shorter"}
        )

    # Handle congestion avoidance
    if changes.get("avoid_congestion"):
        current_constraints.setdefault("soft_prefs", []).append(
            {"type": "traffic", "direction": "avoid_congestion"}
        )

    # Handle new soft preferences
    new_pref = changes.get("add_soft_pref")
    if new_pref:
        current_constraints.setdefault("soft_prefs", []).append(new_pref)

    # Handle clear preferences
    if changes.get("clear_preferences"):
        current_constraints["soft_prefs"] = []

    # Handle full restart
    if changes.get("clear_state"):
        return {}  # Return empty to signal restart

    return current_constraints


def dialogue_manager(state: RouteState) -> dict:
    """
    Agent 7: Manage dialogue, format output, and handle memory.

    Inputs from state:
        - candidate_routes, reflection_score, reflection_reason
        - dialogue_history, user_memory
        - user_input (for feedback detection)

    Outputs to state:
        - final_output: Structured output with natural language response
        - dialogue_history: Updated with new turn
        - user_memory: Updated preferences (written to Redis/PostgreSQL)
    """
    candidate_routes = state.get("candidate_routes", [])
    reflection_score = state.get("reflection_score", 0.0)
    reflection_reason = state.get("reflection_reason", "")
    user_input = state.get("user_input", "")
    dialogue_history = state.get("dialogue_history", [])
    user_memory = state.get("user_memory", {})
    session_id = state.get("session_id", "default")
    user_id = state.get("user_id", "")
    constraints = state.get("constraints", {})

    logger.info(
        "Agent 7 (Dialogue Manager): routes=%d score=%.2f history=%d turns",
        len(candidate_routes), reflection_score, len(dialogue_history),
    )

    # === Step 1: Detect feedback from user input ===
    feedback = None
    try:
        messages = build_dialogue_manager_messages(
            candidate_routes, reflection_score, reflection_reason,
            user_input, dialogue_history,
        )
        result = _call_llm(messages)
        feedback = result.get("detected_feedback", {})
        natural_response = result.get("natural_response", "")
    except Exception:
        feedback = rule_based_feedback_detect(user_input)
        natural_response = _format_routes_naturally(
            candidate_routes, reflection_score, reflection_reason
        )

    logger.info(
        "Feedback detected: type=%s has_feedback=%s",
        feedback.get("feedback_type"), feedback.get("has_feedback"),
    )

    # === Step 2: Apply feedback to constraints ===
    updated_constraints = constraints
    if feedback.get("has_feedback"):
        updated_constraints = _apply_feedback_to_constraints(feedback, constraints)

    # === Step 3: Update session preferences ===
    session_prefs = {
        "last_score": reflection_score,
        "last_route_count": len(candidate_routes),
        "last_feedback_type": feedback.get("feedback_type", "none"),
    }
    if constraints.get("hard_constraints"):
        session_prefs["last_hard_constraints"] = constraints["hard_constraints"]
    set_session_prefs(session_id, session_prefs)

    # === Step 4: Append to dialogue history ===
    append_dialogue(session_id, "user", user_input)
    if natural_response:
        append_dialogue(session_id, "assistant", natural_response)

    # === Step 5: Update long-term memory ===
    if user_id and candidate_routes:
        try:
            best_route = candidate_routes[0]
            update_user_profile(
                user_id,
                preferences={
                    "last_constraints": constraints.get("hard_constraints", []),
                    "last_time_type": constraints.get("time", {}).get("type", "any"),
                },
                origin=constraints.get("origin"),
                destination=constraints.get("destination"),
            )

            # Save the best route to history
            save_route(
                user_id=user_id,
                session_id=session_id,
                origin=constraints.get("origin") or config.default_location,
                destination=constraints.get("destination") or config.default_location,
                waypoints=[
                    w.get("location", "") if isinstance(w, dict) else str(w)
                    for w in best_route.get("waypoints", [])
                ],
                distance_meters=int(
                    (best_route.get("estimated_distance_km", 0) or 0) * 1000
                ),
                duration_seconds=int(
                    (best_route.get("estimated_duration_min", 0) or 0) * 60
                ),
                score=reflection_score,
                constraints=constraints,
            )
        except Exception as e:
            logger.warning("Failed to update long-term memory: %s", e)

    # === Step 6: Build final output ===
    final_output = {
        "natural_response": natural_response,
        "candidate_routes": candidate_routes,
        "best_score": reflection_score,
        "best_reason": reflection_reason,
        "feedback_detected": feedback,
        "has_feedback": feedback.get("has_feedback", False),
        "session_id": session_id,
        "generated_at": datetime.now().isoformat(),
    }

    import copy
    updated_history = copy.deepcopy(dialogue_history)
    updated_history.append({"role": "user", "content": user_input})
    if natural_response:
        updated_history.append({"role": "assistant", "content": natural_response})

    logger.info("Agent 7 complete: response_length=%d", len(natural_response))

    return {
        "final_output": final_output,
        "dialogue_history": updated_history,
        "user_memory": user_memory,
    }
