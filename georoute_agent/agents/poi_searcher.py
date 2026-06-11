"""
Agent 2 · POI 检索 (POI Searcher)

Searches for Points of Interest based on hard constraints using Amap API.
Maps constraint keywords to Amap POI type codes and performs parallel searches.

Pure tool-call node — no LLM involved.
"""

import logging
from typing import Any

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState
from georoute_agent.tools.amap_poi import search_poi_around, get_poi_detail

logger = logging.getLogger(__name__)


def _get_user_location(state: RouteState) -> str:
    """
    Determine the user's current location for POI search center.

    Priority: origin from constraints > user_memory common_origin > default
    """
    constraints = state.get("constraints", {})
    user_memory = state.get("user_memory", {})

    origin = constraints.get("origin", "")
    if origin:
        # TODO: geocode origin string to coordinates
        # For now, use default location
        pass

    if user_memory.get("common_origin"):
        # TODO: geocode
        pass

    return config.default_location


def _map_constraints_to_poi_types(hard_constraints: list[str]) -> dict[str, str]:
    """
    Map user constraint keywords to Amap POI type codes.

    Returns:
        Dict of {constraint_name: poi_type_code}
    """
    mapping = {}
    for constraint in hard_constraints:
        poi_code = config.constraint_to_poi_types.get(constraint)
        if poi_code:
            mapping[constraint] = poi_code
        else:
            logger.debug("No POI type mapping for constraint: %s", constraint)
    return mapping


def poi_searcher(state: RouteState) -> dict:
    """
    Agent 2: Search for POIs matching hard constraints.

    Inputs from state:
        - constraints.hard_constraints: List of constraint keywords
        - user_memory: May contain user location

    Outputs to state:
        - poi_results: List of POI dicts with name, location, type, distance, rating
    """
    constraints = state.get("constraints", {})
    hard_constraints = constraints.get("hard_constraints", [])
    user_memory = state.get("user_memory", {})

    logger.info(
        "Agent 2 (POI Searcher): searching for constraints: %s",
        hard_constraints,
    )

    if not hard_constraints:
        logger.info("No hard constraints to search for, returning empty POI list")
        return {"poi_results": []}

    location = _get_user_location(state)
    poi_type_map = _map_constraints_to_poi_types(hard_constraints)

    # Group POI types to minimize API calls
    # Deduplicate the same type codes while preserving constraint names
    unique_types = {}
    for constraint, poi_type in poi_type_map.items():
        if poi_type not in unique_types:
            unique_types[poi_type] = []
        unique_types[poi_type].append(constraint)

    all_pois = []
    seen_ids = set()

    # Search for each unique POI type
    for poi_type, constraint_names in unique_types.items():
        try:
            results = search_poi_around.invoke({
                "location": location,
                "poi_type": poi_type,
                "radius": config.default_search_radius,
            })

            # Tag each POI with which constraint it satisfies
            for poi in results:
                poi_id = poi.get("id", "")
                if poi_id and poi_id not in seen_ids:
                    poi["satisfies_constraints"] = constraint_names
                    seen_ids.add(poi_id)
                    all_pois.append(poi)

            logger.info(
                "POI search for %s (%s): found %d results",
                constraint_names, poi_type, len(results),
            )
        except Exception as e:
            logger.error(
                "POI search failed for type %s: %s. Continuing with partial results.",
                poi_type, e,
            )
            continue

    # Sort by rating (desc) then distance (asc)
    def sort_key(poi):
        rating = poi.get("rating", "")
        try:
            r = float(rating)
        except (ValueError, TypeError):
            r = 0
        distance = poi.get("distance", "")
        try:
            d = float(distance)
        except (ValueError, TypeError):
            d = 99999
        return (-r, d)

    all_pois.sort(key=sort_key)

    logger.info(
        "Agent 2 complete: %d total POIs found for %d constraints",
        len(all_pois), len(hard_constraints),
    )

    # Mark data freshness
    for poi in all_pois:
        poi["data_freshness"] = "fresh"

    return {"poi_results": all_pois}
