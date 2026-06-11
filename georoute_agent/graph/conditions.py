"""
Conditional edge functions for the LangGraph state machine.

These functions determine which node to route to next based on
the current state values.
"""

import logging

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState

logger = logging.getLogger(__name__)


def should_retry(state: RouteState) -> str:
    """
    Conditional edge from reflector:
        - score >= threshold (0.7) → "output" (go to dialogue_manager)
        - retry_count >= max (3) → "output" (force output)
        - otherwise → "replan" (go back to route_planner)

    Args:
        state: Current RouteState after reflector node.

    Returns:
        "output" to proceed to dialogue_manager, or
        "replan" to return to route_planner.
    """
    score = state.get("reflection_score", 0.0)
    retries = state.get("retry_count", 0)

    logger.info(
        "Condition: should_retry? score=%.2f threshold=%.2f retries=%d/%d",
        score, config.score_threshold, retries, config.max_retries,
    )

    if score >= config.score_threshold:
        logger.info("Score above threshold, proceeding to output")
        return "output"

    if retries >= config.max_retries:
        logger.info("Max retries reached (%d), forcing output", config.max_retries)
        return "output"

    logger.info("Score below threshold and retries available, re-planning")
    return "replan"


def has_feedback(state: RouteState) -> str:
    """
    Conditional edge after dialogue_manager:
        - If user feedback was detected → route back to intent_parser for re-processing
        - If feedback_type is "restart" → clear state and go to intent_parser
        - Otherwise → END (complete)

    Args:
        state: Current RouteState after dialogue_manager.

    Returns:
        "reprocess" to handle feedback, or "end" to complete.
    """
    final_output = state.get("final_output", {})
    feedback = final_output.get("feedback_detected", {})
    has_fb = feedback.get("has_feedback", False)

    if has_fb:
        fb_type = feedback.get("feedback_type", "none")
        logger.info("Feedback detected: type=%s, re-processing", fb_type)
        return "reprocess"

    logger.info("No feedback, ending dialogue")
    return "end"
