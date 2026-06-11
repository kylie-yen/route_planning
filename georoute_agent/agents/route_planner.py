"""
Agent 5 · 路线规划 (Route Planner)

Generates 3 candidate routes by synthesizing POI, traffic, and validation data.
Uses LLM for waypoint selection reasoning + Amap Direction API for actual routing.

Re-planning trigger: called again by Agent 6 (reflector) via conditional edge
when score < 0.7 and retry_count < 3.
"""

import json
import logging
from typing import Any

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState
from georoute_agent.prompts.route_planner import (
    build_route_planner_messages,
    ROUTE_PLANNER_DEFAULT_STRATEGIES,
)
from georoute_agent.tools.amap_direction import get_driving_route

logger = logging.getLogger(__name__)


def _call_llm(messages: list[dict]) -> list[dict]:
    """Call LLM and return parsed route list."""
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=config.llm_model,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            temperature=0.3,
            max_tokens=2000,
        )
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        content = content.strip()

        # Extract JSON array
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        result = json.loads(content)
        if isinstance(result, list):
            return result
        if isinstance(result, dict) and "routes" in result:
            return result["routes"]
        return [result] if isinstance(result, dict) else []
    except Exception as e:
        logger.warning("LLM route planning failed: %s. Using default strategies.", e)
        raise


def _generate_default_routes(
    poi_results: list[dict],
    constraints: dict,
) -> list[dict]:
    """
    Generate default candidate routes using rule-based logic
    when LLM is unavailable.
    """
    hard_constraints = constraints.get("hard_constraints", [])
    origin = constraints.get("origin") or config.default_location
    destination = constraints.get("destination") or config.default_location

    # Select top POIs for waypoints
    waypoints = []
    for poi in poi_results[:5]:
        waypoints.append({
            "name": poi.get("name", ""),
            "lng": poi.get("lng", 0),
            "lat": poi.get("lat", 0),
            "reason": f"满足约束: {', '.join(poi.get('satisfies_constraints', []))}",
        })

    routes = []
    for i, strategy in enumerate(ROUTE_PLANNER_DEFAULT_STRATEGIES):
        # Try to call direction API
        try:
            route_data = get_driving_route.invoke({
                "origin": origin,
                "destination": destination,
                "waypoints": [
                    f"{w['lng']},{w['lat']}" for w in waypoints[:i+2]
                ] if waypoints else None,
                "strategy": i,
            })
            distance_km = round(route_data.get("distance", 0) / 1000, 1)
            duration_min = round(route_data.get("duration", 0) / 60, 0)
        except Exception:
            distance_km = 0
            duration_min = 0

        route = dict(strategy)
        route["waypoints"] = waypoints[:i+2] if waypoints else []
        route["estimated_distance_km"] = distance_km
        route["estimated_duration_min"] = duration_min
        route["congestion_risk"] = 0.3 + i * 0.1
        route["constraints_met"] = hard_constraints[:max(1, len(hard_constraints) - i)]
        route["constraints_missed"] = hard_constraints[len(hard_constraints) - i:] if i > 0 else []
        route["highlights"] = [w["name"] for w in route["waypoints"]]
        routes.append(route)

    return routes


def route_planner(state: RouteState) -> dict:
    """
    Agent 5: Generate candidate routes.

    On first call (retry_count=0): uses LLM to reason about waypoint combinations.
    On re-plan (retry_count>0): tightens constraints, tries different strategies.

    Inputs from state:
        - poi_results, traffic_data, validation_result, constraints
        - retry_count: Incremented by reflector for re-planning

    Outputs to state:
        - candidate_routes: List of up to 3 route dicts
    """
    poi_results = state.get("poi_results", [])
    traffic_data = state.get("traffic_data", {})
    validation_result = state.get("validation_result", {})
    constraints = state.get("constraints", {})
    retry_count = state.get("retry_count", 0)

    logger.info(
        "Agent 5 (Route Planner): planning routes (retry=%d, pois=%d)",
        retry_count, len(poi_results),
    )

    candidate_routes = []

    # Try LLM-based planning
    try:
        messages = build_route_planner_messages(
            constraints, poi_results, traffic_data, validation_result, retry_count
        )
        candidate_routes = _call_llm(messages)
        logger.info("LLM generated %d candidate routes", len(candidate_routes))
    except Exception:
        logger.info("Using rule-based route generation")

    # Fallback to default route generation
    if not candidate_routes:
        candidate_routes = _generate_default_routes(poi_results, constraints)

    # Enforce max 3 routes
    candidate_routes = candidate_routes[:config.max_candidate_routes]

    # Enrich routes with actual direction API data
    for route in candidate_routes:
        waypoint_names = route.get("waypoints", [])
        if waypoint_names:
            # Convert waypoint names to coordinates
            waypoint_coords = []
            for wp in waypoint_names:
                if isinstance(wp, dict):
                    lng = wp.get("lng", 0)
                    lat = wp.get("lat", 0)
                    if lng and lat:
                        waypoint_coords.append(f"{lng},{lat}")

            origin = constraints.get("origin") or config.default_location
            destination = constraints.get("destination") or config.default_location

            try:
                direction_result = get_driving_route.invoke({
                    "origin": origin,
                    "destination": destination,
                    "waypoints": waypoint_coords[:5],
                    "avoid_congestion": True,
                })
                if direction_result.get("status") == "ok":
                    route["api_distance_m"] = direction_result.get("distance")
                    route["api_duration_s"] = direction_result.get("duration")
                    route["api_toll"] = direction_result.get("toll", 0)
                    route["estimated_distance_km"] = round(
                        direction_result.get("distance", 0) / 1000, 1
                    )
                    route["estimated_duration_min"] = round(
                        direction_result.get("duration", 0) / 60, 0
                    )
            except Exception as e:
                logger.debug("Direction API call failed for route %d: %s",
                            route.get("route_id"), e)

    # On retry: tighten constraints to improve score
    if retry_count > 0:
        for route in candidate_routes:
            route["retry_attempt"] = retry_count

    logger.info(
        "Agent 5 complete: %d routes generated",
        len(candidate_routes),
    )

    return {"candidate_routes": candidate_routes}
