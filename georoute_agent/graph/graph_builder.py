"""
LangGraph StateGraph builder for GeoRoute Agent.

Assembles the 7 Agent nodes with:
    - Parallel fan-out from intent_parser to poi_searcher/traffic_analyzer/constraint_validator
    - Fan-in to route_planner
    - Conditional edge from reflector (replan or output)
    - Final output through dialogue_manager

Graph flow:
    intent_parser
        ├── poi_searcher ──────────┐
        ├── traffic_analyzer ──────┤
        └── constraint_validator ──┘
                    │
              route_planner
                    │
               reflector
              ╱         ╲
        (replan)     (output)
            │            │
    route_planner   dialogue_manager
            │            │
       reflector       END
"""

import logging
from typing import Optional

from langgraph.graph import StateGraph, END

from georoute_agent.graph.state import RouteState, create_initial_state
from georoute_agent.graph.conditions import should_retry, has_feedback
from georoute_agent.agents.intent_parser import intent_parser
from georoute_agent.agents.poi_searcher import poi_searcher
from georoute_agent.agents.traffic_analyzer import traffic_analyzer
from georoute_agent.agents.constraint_validator import constraint_validator
from georoute_agent.agents.route_planner import route_planner
from georoute_agent.agents.reflector import reflector
from georoute_agent.agents.dialogue_manager import dialogue_manager

logger = logging.getLogger(__name__)


def _init_retry_count(state: RouteState) -> dict:
    """Initialize retry_count when entering route_planner from intent_parser."""
    # Only reset if this is the first entry (not a re-plan)
    current = state.get("retry_count", 0)
    if "retry_count" not in state or current == 0:
        return {"retry_count": 0}
    return {}


def _increment_retry_count(state: RouteState) -> dict:
    """Increment retry_count before re-entering route_planner."""
    current = state.get("retry_count", 0)
    return {"retry_count": current + 1}


def build_route_planning_graph() -> StateGraph:
    """
    Build the complete LangGraph state machine for route planning.

    Returns:
        A compiled StateGraph ready for invocation.
    """
    # Create the state graph
    workflow = StateGraph(RouteState)

    # === Register Nodes ===
    workflow.add_node("intent_parser", intent_parser)
    workflow.add_node("poi_searcher", poi_searcher)
    workflow.add_node("traffic_analyzer", traffic_analyzer)
    workflow.add_node("constraint_validator", constraint_validator)
    workflow.add_node("route_planner", route_planner)
    workflow.add_node("reflector", reflector)
    workflow.add_node("dialogue_manager", dialogue_manager)

    # === Entry Point ===
    workflow.set_entry_point("intent_parser")

    # === Parallel Fan-Out: intent_parser → 3 parallel agents ===
    workflow.add_edge("intent_parser", "poi_searcher")
    workflow.add_edge("intent_parser", "traffic_analyzer")
    workflow.add_edge("intent_parser", "constraint_validator")

    # === Fan-In: all 3 parallel agents → route_planner ===
    workflow.add_edge("poi_searcher", "route_planner")
    workflow.add_edge("traffic_analyzer", "route_planner")
    workflow.add_edge("constraint_validator", "route_planner")

    # === route_planner → reflector ===
    workflow.add_edge("route_planner", "reflector")

    # === Conditional Edge: reflector → route_planner (replan) or dialogue_manager (output) ===
    workflow.add_conditional_edges(
        "reflector",
        should_retry,
        {
            "replan": "route_planner",
            "output": "dialogue_manager",
        },
    )

    # === Final Edge ===
    workflow.add_edge("dialogue_manager", END)

    # Compile
    app = workflow.compile()
    logger.info("LangGraph route planning graph compiled successfully")

    return app


# ============================================================
# High-level execution API
# ============================================================

class RoutePlanningAgent:
    """
    High-level API for the GeoRoute Agent.

    Usage:
        agent = RoutePlanningAgent()
        result = agent.plan("周末带娃自驾，要有草坪和厕所")
        # For multi-turn:
        result = agent.feedback("太远了", session_id="abc123")
    """

    def __init__(self):
        self.graph = build_route_planning_graph()

    def plan(
        self,
        user_input: str,
        session_id: str = "default",
        user_id: Optional[str] = None,
        user_memory: Optional[dict] = None,
        dialogue_history: Optional[list[dict]] = None,
    ) -> dict:
        """
        Execute a full route planning pipeline.

        Args:
            user_input: Natural language route request.
            session_id: Session identifier for memory.
            user_id: Optional user identifier.
            user_memory: Pre-loaded user profile.
            dialogue_history: Previous conversation.

        Returns:
            Final output dict with routes, scores, and natural language response.
        """
        initial_state = create_initial_state(
            user_input=user_input,
            session_id=session_id,
            user_id=user_id,
            user_memory=user_memory or {},
            dialogue_history=dialogue_history or [],
        )

        logger.info("Starting route planning: session=%s input=%s",
                     session_id, user_input[:80])

        final_state = self.graph.invoke(initial_state)

        logger.info("Route planning complete: score=%.2f",
                     final_state.get("reflection_score", 0))

        return final_state.get("final_output", {})

    def feedback(
        self,
        user_input: str,
        session_id: str = "default",
        user_id: Optional[str] = None,
    ) -> dict:
        """
        Process user feedback for multi-turn dialogue.

        Loads existing session state from memory and re-enters
        the planning pipeline with updated constraints.

        Args:
            user_input: Feedback text (e.g., "太远了").
            session_id: Session to load state from.
            user_id: User identifier.

        Returns:
            Updated final output dict.
        """
        from georoute_agent.memory.short_term import (
            get_dialogue_history,
            get_session_prefs,
        )
        from georoute_agent.memory.long_term import get_user_profile

        # Load session state
        history = get_dialogue_history(session_id)
        prefs = get_session_prefs(session_id)
        memory = {}
        if user_id:
            memory = get_user_profile(user_id)

        # Merge session prefs into memory
        if prefs:
            memory.setdefault("preferences", {}).update(prefs)

        # Run full pipeline with context
        return self.plan(
            user_input=user_input,
            session_id=session_id,
            user_id=user_id,
            user_memory=memory,
            dialogue_history=history,
        )

    def stream(
        self,
        user_input: str,
        session_id: str = "default",
        user_id: Optional[str] = None,
    ):
        """
        Stream the planning process node by node.
        Yields state updates after each node completes.

        Args:
            user_input: Natural language route request.
            session_id: Session identifier.
            user_id: User identifier.

        Yields:
            Dict with node name and current state.
        """
        initial_state = create_initial_state(
            user_input=user_input,
            session_id=session_id,
            user_id=user_id,
        )

        for event in self.graph.stream(initial_state):
            yield event


# Singleton instance
route_agent = RoutePlanningAgent()
