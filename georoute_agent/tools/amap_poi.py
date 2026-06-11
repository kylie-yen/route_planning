"""
Amap (高德) POI search and detail API tools as LangChain Tools.

APIs:
    - /v3/place/around  — Search POIs around a location by type
    - /v3/place/detail  — Get detailed info for a specific POI
"""

import logging
from typing import Optional

import requests
from langchain_core.tools import tool

from georoute_agent.config import config

logger = logging.getLogger(__name__)


def _call_amap(endpoint: str, params: dict) -> dict:
    """
    Call the Amap REST API with error handling.

    Args:
        endpoint: API path (e.g., "/v3/place/around").
        params: Query parameters dict.

    Returns:
        Parsed JSON response or error dict with "status": "error".
    """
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
                "Amap API returned non-success: %s %s",
                endpoint, data.get("info", "unknown error")
            )
            return {"status": "error", "info": data.get("info", "API error"), "raw": data}
        return data
    except requests.RequestException as e:
        logger.error("Amap API request failed: %s — %s", endpoint, e)
        return {"status": "error", "info": str(e), "raw": {}}


@tool
def search_poi_around(
    location: str,
    poi_type: str,
    radius: int = 5000,
    keywords: Optional[str] = None,
) -> list[dict]:
    """
    Search for POIs around a given location using Amap POI search API.

    Args:
        location: Center point as "lng,lat" (e.g., "116.397,39.909").
        poi_type: Amap POI type code(s), pipe-separated (e.g., "200300|110101").
        radius: Search radius in meters (default 5000).
        keywords: Optional additional keywords to filter results.

    Returns:
        List of POI dicts with keys: id, name, type, location, address, distance, rating.
        Returns empty list on failure.
    """
    params = {
        "location": location,
        "types": poi_type,
        "radius": str(radius),
        "offset": "20",
        "page": "1",
        "extensions": "all",
    }
    if keywords:
        params["keywords"] = keywords

    logger.info(
        "Searching POI: location=%s type=%s radius=%d",
        location, poi_type, radius,
    )
    data = _call_amap("/v3/place/around", params)

    if data.get("status") == "error":
        logger.warning("POI search failed, returning empty list")
        return []

    pois = data.get("pois", [])
    result = []
    for poi in pois:
        loc = poi.get("location", "")
        lng, lat = (loc.split(",") if "," in loc else ("0", "0"))
        result.append({
            "id": poi.get("id", ""),
            "name": poi.get("name", ""),
            "type": poi.get("type", ""),
            "type_name": poi.get("typecode", ""),
            "location": loc,
            "lng": float(lng) if lng else 0.0,
            "lat": float(lat) if lat else 0.0,
            "address": poi.get("address", ""),
            "distance": poi.get("distance", ""),
            "rating": poi.get("biz_ext", {}).get("rating", ""),
            "tel": poi.get("tel", ""),
            "photos": poi.get("photos", []),
        })

    logger.info("POI search returned %d results", len(result))
    return result


@tool
def get_poi_detail(poi_id: str) -> dict:
    """
    Get detailed information for a specific POI.

    Args:
        poi_id: The POI ID from Amap.

    Returns:
        POI detail dict with parking, opening_hours, facilities, rating, etc.
        Returns empty dict on failure.
    """
    params = {"id": poi_id}
    logger.info("Getting POI detail: id=%s", poi_id)
    data = _call_amap("/v3/place/detail", params)

    if data.get("status") == "error":
        logger.warning("POI detail failed for id=%s", poi_id)
        return {}

    pois = data.get("pois", [])
    if not pois:
        return {}

    poi = pois[0]
    deep_info = poi.get("deep_info", {})
    biz_ext = poi.get("biz_ext", {})

    return {
        "id": poi.get("id", ""),
        "name": poi.get("name", ""),
        "type": poi.get("type", ""),
        "location": poi.get("location", ""),
        "address": poi.get("address", ""),
        "tel": poi.get("tel", ""),
        "website": poi.get("website", ""),
        "email": poi.get("email", ""),
        "photos": poi.get("photos", []),
        "rating": biz_ext.get("rating", ""),
        "cost": biz_ext.get("cost", ""),
        "opening_hours": biz_ext.get("opentime", ""),
        "parking": deep_info.get("parking_type", ""),
        "business_area": poi.get("business_area", ""),
        "pname": poi.get("pname", ""),  # province
        "cityname": poi.get("cityname", ""),
        "adname": poi.get("adname", ""),  # district
    }
