"""
Amap (高德) Driving Direction API tool.

API: /v3/direction/driving — Calculate driving route with optional waypoints.
"""

import logging
from typing import Optional

import requests
from langchain_core.tools import tool

from georoute_agent.config import config

logger = logging.getLogger(__name__)


def _call_amap(endpoint: str, params: dict) -> dict:
    """Call Amap API with error handling."""
    params["key"] = config.amap_api_key
    params.setdefault("output", "JSON")

    try:
        resp = requests.get(
            f"{config.amap_base_url}{endpoint}",
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            logger.warning(
                "Amap direction API error: %s", data.get("info", "unknown")
            )
            return {"status": "error", "info": data.get("info", "API error"), "raw": data}
        return data
    except requests.RequestException as e:
        logger.error("Amap direction API request failed: %s", e)
        return {"status": "error", "info": str(e), "raw": {}}


@tool
def get_driving_route(
    origin: str,
    destination: str,
    waypoints: Optional[list[str]] = None,
    strategy: int = 0,
    avoid_highways: bool = False,
    avoid_congestion: bool = True,
) -> dict:
    """
    Calculate a driving route between origin and destination with optional waypoints.

    Args:
        origin: Start point as "lng,lat".
        destination: End point as "lng,lat".
        waypoints: Optional list of waypoint coordinates ["lng,lat", ...].
                   Max 30 waypoints (Amap limit).
        strategy: Route strategy:
            0 = fastest (default)
            1 = avoid toll
            2 = shortest distance
            3 = avoid highways
            5 = multi-strategy (congestion + toll + distance balanced)
        avoid_highways: Whether to avoid highways.
        avoid_congestion: Whether to prefer less congested routes.

    Returns:
        Route dict with:
            - distance: total distance in meters
            - duration: estimated duration in seconds
            - toll: toll fee if any
            - steps: list of navigation steps
            - polyline: route polyline for map display
            - traffic_light_count: number of traffic lights
        Returns error dict on failure.
    """
    # Build waypoint string (max 30 per Amap limit)
    waypoint_str = ""
    if waypoints:
        limited = waypoints[:30]
        waypoint_str = ";".join(limited)

    params = {
        "origin": origin,
        "destination": destination,
        "strategy": str(strategy),
        "extensions": "all",
    }

    if waypoint_str:
        params["waypoints"] = waypoint_str

    if avoid_congestion:
        # Use strategy 5 for multi-factor optimization including congestion
        if strategy == 0:
            params["strategy"] = "5"

    if avoid_highways:
        params["strategy"] = "3"

    logger.info(
        "Requesting driving route: %s -> %s, waypoints=%d",
        origin, destination, len(waypoints or []),
    )

    data = _call_amap("/v3/direction/driving", params)

    if data.get("status") == "error":
        logger.warning("Direction API failed, returning error")
        return {
            "status": "error",
            "distance": 0,
            "duration": 0,
            "toll": 0,
            "steps": [],
            "polyline": "",
            "error": data.get("info", "Unknown error"),
        }

    route_data = data.get("route", {})
    paths = route_data.get("paths", [])

    if not paths:
        return {
            "status": "no_route",
            "distance": 0,
            "duration": 0,
            "toll": 0,
            "steps": [],
            "polyline": "",
            "error": "No route found",
        }

    # Use the first (optimal) path
    path = paths[0]

    steps = []
    for step in path.get("steps", []):
        tmc_info = step.get("tmcs", [])
        steps.append({
            "instruction": step.get("instruction", ""),
            "road": step.get("road", ""),
            "distance": int(step.get("distance", 0)),
            "duration": int(step.get("duration", 0)),
            "orientation": step.get("orientation", ""),
            "action": step.get("action", ""),
            "assistant_action": step.get("assistant_action", ""),
            "polyline": step.get("polyline", ""),
            "tmc_status": tmc_info[0].get("status", "") if tmc_info else "",
        })

    result = {
        "status": "ok",
        "distance": int(path.get("distance", 0)),          # meters
        "duration": int(path.get("duration", 0)),          # seconds
        "strategy": path.get("strategy", ""),
        "toll": float(path.get("tolls", 0)),               # 元
        "toll_distance": int(path.get("toll_distance", 0)),
        "traffic_light_count": int(path.get("traffic_lights", 0)),
        "steps": steps,
        "restriction": path.get("restriction", ""),
        "polyline": "",
    }

    logger.info(
        "Route result: distance=%dm duration=%ds toll=%.1f steps=%d",
        result["distance"], result["duration"], result["toll"], len(steps),
    )
    return result


@tool
def batch_get_routes(
    origins: list[str],
    destinations: list[str],
    waypoint_sets: Optional[list[list[str]]] = None,
) -> list[dict]:
    """
    Batch calculate multiple routes in one call.

    Args:
        origins: List of origin coordinates.
        destinations: List of destination coordinates (same length as origins).
        waypoint_sets: Optional list of waypoint lists for each route.

    Returns:
        List of route result dicts.
    """
    results = []
    for i, (origin, dest) in enumerate(zip(origins, destinations)):
        wps = waypoint_sets[i] if waypoint_sets and i < len(waypoint_sets) else None
        route = get_driving_route.invoke({
            "origin": origin,
            "destination": dest,
            "waypoints": wps,
        })
        results.append(route)
    return results
