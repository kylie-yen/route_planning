"""
Amap (高德) Traffic Status API tool.

API: /v3/traffic/status/rectangle — Query real-time traffic congestion
      in a rectangular area.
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
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            logger.warning(
                "Amap traffic API error: %s", data.get("info", "unknown")
            )
            return {"status": "error", "info": data.get("info", "API error"), "raw": data}
        return data
    except requests.RequestException as e:
        logger.error("Amap traffic API request failed: %s", e)
        return {"status": "error", "info": str(e), "raw": {}}


@tool
def get_traffic_status(
    rectangle: str,
    level: Optional[str] = None,
    extensions: str = "all",
) -> dict:
    """
    Query real-time traffic congestion data for a rectangular area.

    Args:
        rectangle: Area as "lng1,lat1;lng2,lat2" (bottom-left;top-right).
                   Max diagonal distance ~10km per Amap limits.
        level: Road level filter. Default: all. Options: 1-6.
        extensions: "base" for basic or "all" for detailed (default "all").

    Returns:
        Traffic data dict with:
            - congestion_index: float [0,1] — overall congestion level
            - roads: list of road segments with speed, status, polyline
            - description: human-readable summary
        Returns error dict on failure.
    """
    params = {
        "rectangle": rectangle,
        "extensions": extensions,
    }
    if level:
        params["level"] = level

    logger.info("Querying traffic status for: %s", rectangle)
    data = _call_amap("/v3/traffic/status/rectangle", params)

    if data.get("status") == "error":
        logger.warning("Traffic query failed, returning defaults")
        return {
            "status": "degraded",
            "congestion_index": 0.5,
            "description": "交通数据获取失败，使用默认值",
            "roads": [],
        }

    traffic_info = data.get("trafficinfo", {})
    roads = traffic_info.get("roads", [])

    # Calculate overall congestion index from road data
    total_speed_ratio = 0.0
    road_count = 0
    road_details = []

    for road in roads:
        # Amap returns status: 0=unknown, 1=smooth, 2=slow, 3=congested, 4=severe
        status_code = int(road.get("status", 0))
        speed = float(road.get("speed", 0))
        name = road.get("name", "")

        # Normalize to [0,1] where 1 = congested
        congestion_level = {0: 0.5, 1: 0.0, 2: 0.33, 3: 0.67, 4: 1.0}.get(
            status_code, 0.5
        )

        total_speed_ratio += congestion_level
        road_count += 1

        road_details.append({
            "name": name,
            "status": status_code,
            "status_desc": {
                0: "未知", 1: "畅通", 2: "缓行", 3: "拥堵", 4: "严重拥堵"
            }.get(status_code, "未知"),
            "speed": f"{speed} km/h",
            "congestion_level": congestion_level,
            "direction": road.get("direction", ""),
            "polyline": road.get("polyline", ""),
        })

    congestion_index = (
        round(total_speed_ratio / road_count, 2) if road_count > 0 else 0.5
    )

    # Build description
    if congestion_index < 0.3:
        desc = "交通畅通"
    elif congestion_index < 0.5:
        desc = "轻微拥堵"
    elif congestion_index < 0.7:
        desc = "中度拥堵"
    else:
        desc = "严重拥堵"

    result = {
        "status": "ok",
        "congestion_index": congestion_index,
        "description": desc,
        "roads": road_details,
        "road_count": road_count,
        "update_time": traffic_info.get("updatetime", ""),
    }

    logger.info("Traffic status: index=%.2f roads=%d", congestion_index, road_count)
    return result


def estimate_congestion_for_time(
    base_congestion_index: float,
    time_type: str,
    specific_time: Optional[str] = None,
) -> float:
    """
    Adjust congestion index based on time of day/week pattern.

    Args:
        base_congestion_index: Current/real-time congestion index [0,1].
        time_type: "weekday", "weekend", "holiday", or "specific".
        specific_time: Optional HH:MM time string (e.g., "08:00").

    Returns:
        Adjusted congestion index [0,1].
    """
    adjusted = base_congestion_index

    if time_type == "weekday":
        if specific_time:
            hour = int(specific_time.split(":")[0])
            if 7 <= hour <= 9:    # Morning rush
                adjusted = min(1.0, base_congestion_index * 1.8)
            elif 17 <= hour <= 19:  # Evening rush
                adjusted = min(1.0, base_congestion_index * 1.6)
    elif time_type == "weekend":
        if specific_time:
            hour = int(specific_time.split(":")[0])
            if 10 <= hour <= 12:  # Weekend morning outings
                adjusted = min(1.0, base_congestion_index * 1.3)
            elif 16 <= hour <= 18:  # Weekend return rush
                adjusted = min(1.0, base_congestion_index * 1.2)
    elif time_type == "holiday":
        # Holidays typically have less traffic in cities
        adjusted = max(0.1, base_congestion_index * 0.7)

    return round(adjusted, 2)
