"""
Agent 3 · 交通预测 (Traffic Analyzer)

Queries real-time traffic congestion data and adjusts based on
time-of-day/week patterns. Generates congestion risk heat scores.

Pure tool-call node with rule-based time adjustment.
"""

import logging
from typing import Any

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState
from georoute_agent.tools.amap_traffic import (
    get_traffic_status,
    estimate_congestion_for_time,
)

logger = logging.getLogger(__name__)


def _build_traffic_rectangle(
    poi_results: list[dict],
    origin: str = None,
    destination: str = None,
) -> str:
    """
    Build a bounding rectangle covering POIs, origin, and destination.

    Uses the default location as center with a ~10km spread if no
    specific POIs are available.

    Returns:
        Rectangle string "lng1,lat1;lng2,lat2"
    """
    if origin:
        origin = origin
    if not poi_results and not origin:
        # Default: Beijing city center, ~10km spread
        lng, lat = 116.397428, 39.90923
        return f"{lng - 0.05},{lat - 0.05};{lng + 0.05},{lat + 0.05}"

    # Collect all coordinates
    lngs = []
    lats = []

    for poi in poi_results:
        lng = poi.get("lng", 0)
        lat = poi.get("lat", 0)
        if lng and lat:
            lngs.append(lng)
            lats.append(lat)

    # Add origin/destination if available
    for coord_str in [origin, destination]:
        if coord_str and "," in coord_str:
            parts = coord_str.split(",")
            try:
                lngs.append(float(parts[0]))
                lats.append(float(parts[1]))
            except (ValueError, IndexError):
                pass

    if not lngs:
        return _build_traffic_rectangle([])

    # Add padding (~5km)
    min_lng, max_lng = min(lngs), max(lngs)
    min_lat, max_lat = min(lats), max(lats)

    span_lng = max(max_lng - min_lng, 0.02)
    span_lat = max(max_lat - min_lat, 0.02)

    pad_lng = span_lng * 0.2
    pad_lat = span_lat * 0.2

    return (
        f"{min_lng - pad_lng:.6f},{min_lat - pad_lat:.6f};"
        f"{max_lng + pad_lng:.6f},{max_lat + pad_lat:.6f}"
    )


def traffic_analyzer(state: RouteState) -> dict:
    """
    Agent 3: Analyze traffic conditions for the route area.

    Inputs from state:
        - constraints.time: Time type and specific time
        - poi_results: POI locations (to determine search area)

    Outputs to state:
        - traffic_data: Dict with congestion_index, roads, description
    """
    constraints = state.get("constraints", {})
    time_info = constraints.get("time", {})
    poi_results = state.get("poi_results", [])
    origin = constraints.get("origin", "")
    destination = constraints.get("destination", "")

    logger.info(
        "Agent 3 (Traffic Analyzer): analyzing for time=%s, pois=%d",
        time_info.get("type", "any"), len(poi_results),
    )

    # Build search rectangle
    rectangle = _build_traffic_rectangle(poi_results, origin, destination)

    try:
        traffic_data = get_traffic_status.invoke({
            "rectangle": rectangle,
            "extensions": "all",
        })
    except Exception as e:
        logger.error("Traffic API call failed: %s. Using defaults.", e)
        traffic_data = {
            "status": "degraded",
            "congestion_index": 0.5,
            "description": "交通数据获取失败，使用默认值",
            "roads": [],
            "data_freshness": "stale",
        }

    # Adjust congestion based on time patterns
    base_index = traffic_data.get("congestion_index", 0.5)
    time_type = time_info.get("type", "any")
    specific_time = time_info.get("specific")

    if time_type != "any":
        adjusted_index = estimate_congestion_for_time(
            base_index, time_type, specific_time
        )
        traffic_data["congestion_index_raw"] = base_index
        traffic_data["congestion_index"] = adjusted_index
        traffic_data["time_adjustment_applied"] = True
        logger.info(
            "Time-adjusted congestion: %.2f -> %.2f (%s %s)",
            base_index, adjusted_index, time_type, specific_time or "",
        )

    # Add risk score breakdown
    index = traffic_data.get("congestion_index", 0.5)
    if index < 0.3:
        risk = "low"
    elif index < 0.5:
        risk = "medium"
    elif index < 0.7:
        risk = "high"
    else:
        risk = "severe"
    traffic_data["congestion_risk"] = risk

    traffic_data["rectangle_searched"] = rectangle

    logger.info(
        "Agent 3 complete: congestion=%.2f risk=%s roads=%d",
        index, risk, traffic_data.get("road_count", 0),
    )

    return {"traffic_data": traffic_data}
