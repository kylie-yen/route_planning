"""
Agent 6 · 反思评估 (Reflector)

Evaluates candidate routes with multi-dimensional scoring and decides
whether to output results or trigger re-planning.

Scoring formula (from PRD):
    final_score = hard_constraint_rate × 0.4 + soft_pref_rate × 0.3
                + (1 - congestion_risk) × 0.2 + route_rationality × 0.1

Conditional edge logic:
    score >= 0.7 OR retry_count >= 3 → route to Agent 7 (dialogue_manager)
    otherwise → route back to Agent 5 (route_planner) with incremented retry_count
"""

import json
import logging
from typing import Any

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState
from georoute_agent.prompts.reflector import (
    build_reflector_messages,
    compute_score,
)

logger = logging.getLogger(__name__)


def _call_llm(messages: list[dict]) -> dict:
    """Call LLM for route evaluation."""
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=config.llm_model,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            temperature=0.0,  # Deterministic for evaluation
            max_tokens=1500,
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
        logger.warning("LLM reflector failed: %s. Using rule-based scoring.", e)
        raise


def _rule_based_evaluate(
    candidate_routes: list[dict],
    constraints: dict,
    validation_result: dict,
) -> dict:
    """
    Rule-based route evaluation fallback.
    Uses heuristics to score each route.
    """
    hard_constraints = constraints.get("hard_constraints", [])
    soft_prefs = constraints.get("soft_prefs", [])
    total_hard = len(hard_constraints) if hard_constraints else 1

    route_scores = []
    for route in candidate_routes:
        # Hard constraint satisfaction
        met = len(route.get("constraints_met", []))
        hard_rate = round(met / total_hard, 2) if total_hard > 0 else 1.0

        # Soft preference satisfaction (heuristic)
        soft_rate = 0.7  # Default
        if soft_prefs:
            soft_rate = 0.6  # Conservative estimate

        # Congestion risk
        congestion = route.get("congestion_risk", 0.5)

        # Route rationality
        duration = route.get("estimated_duration_min", 30)
        distance = route.get("estimated_distance_km", 20)
        # Penalize very long or very short routes
        rationality = 0.8
        if duration > 120 or distance > 100:
            rationality = 0.4
        elif duration < 10:
            rationality = 0.6

        score = compute_score(hard_rate, soft_rate, congestion, rationality)

        route_scores.append({
            "route_id": route.get("route_id", 0),
            "hard_constraint_rate": hard_rate,
            "soft_pref_rate": soft_rate,
            "congestion_risk": congestion,
            "route_rationality": rationality,
            "final_score": score,
            "strengths": route.get("highlights", []),
            "weaknesses": [
                f"未满足约束: {c}" for c in route.get("constraints_missed", [])
            ],
            "reason": f"硬约束满足率{hard_rate*100:.0f}%，综合评分{score:.2f}",
        })

    # Find best route
    best = max(route_scores, key=lambda r: r["final_score"])
    best_score = best["final_score"]

    return {
        "route_scores": route_scores,
        "best_route_id": best["route_id"],
        "overall_assessment": (
            "路线质量良好" if best_score >= 0.7
            else "路线需要优化，触发重规划"
        ),
        "need_replan": best_score < 0.7,
        "replan_reason": "综合评分低于0.7阈值" if best_score < 0.7 else "",
    }


def reflector(state: RouteState) -> dict:
    """
    Agent 6: Evaluate routes and decide next step.

    Inputs from state:
        - candidate_routes: Routes from Agent 5
        - constraints: Original user constraints
        - validation_result: From Agent 4
        - retry_count: Current retry attempt

    Outputs to state:
        - reflection_score: Best route score [0,1]
        - reflection_reason: Natural language explanation
        - retry_count: Incremented if re-planning
    """
    candidate_routes = state.get("candidate_routes", [])
    constraints = state.get("constraints", {})
    validation_result = state.get("validation_result", {})
    retry_count = state.get("retry_count", 0)

    logger.info(
        "Agent 6 (Reflector): evaluating %d routes (retry=%d)",
        len(candidate_routes), retry_count,
    )

    if not candidate_routes:
        logger.warning("No candidate routes to evaluate")
        return {
            "reflection_score": 0.0,
            "reflection_reason": "无候选路线可供评估",
            "retry_count": retry_count,
        }

    # Try LLM-based evaluation
    evaluation = None
    try:
        messages = build_reflector_messages(
            candidate_routes, constraints, validation_result, retry_count
        )
        evaluation = _call_llm(messages)
    except Exception:
        pass

    # Fallback to rule-based
    if not evaluation:
        evaluation = _rule_based_evaluate(
            candidate_routes, constraints, validation_result
        )

    # Extract best score
    route_scores = evaluation.get("route_scores", [])
    best_route_id = evaluation.get("best_route_id", 1)
    best_score = 0.0

    for score_entry in route_scores:
        if score_entry.get("route_id") == best_route_id:
            best_score = score_entry.get("final_score", 0.0)
            break

    if not route_scores:
        best_score = 0.0

    # Determine if re-planning is needed
    # (The actual conditional edge logic is in graph/conditions.py)
    need_replan = evaluation.get("need_replan", best_score < config.score_threshold)

    reason = evaluation.get(
        "overall_assessment",
        f"综合评分: {best_score:.2f}",
    )

    logger.info(
        "Agent 6 complete: best_score=%.2f need_replan=%s",
        best_score, need_replan,
    )

    return {
        "reflection_score": best_score,
        "reflection_reason": reason,
        "retry_count": retry_count,  # Incremented by edge logic
    }
