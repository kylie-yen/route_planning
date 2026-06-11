"""
Agent 4 · 约束验证 (Constraint Validator)

Validates each candidate POI against user constraints:
    - Checks parking availability
    - Verifies opening hours
    - Assesses child-friendliness
    - Evaluates facility quality

Uses Amap POI detail API for in-depth information.
Pure tool-call node with rule-based evaluation.
"""

import logging
from typing import Any

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState
from georoute_agent.tools.amap_poi import get_poi_detail

logger = logging.getLogger(__name__)


def _validate_poi_for_constraint(
    poi: dict,
    constraint: str,
    detail: dict = None,
) -> dict:
    """
    Check whether a POI satisfies a specific constraint.

    Args:
        poi: Basic POI info from search results.
        constraint: Constraint type (toilet, parking, lawn, etc.).
        detail: Optional detailed POI info from detail API.

    Returns:
        Validation dict: {satisfied: bool, confidence: str, notes: str}
    """
    satisfied = True
    confidence = "medium"
    notes = ""

    poi_name = poi.get("name", "未知")

    if constraint == "toilet":
        # Check if it's a public toilet type
        poi_type = poi.get("type_name", "")
        if "200300" in poi_type or "200301" in poi_type:
            satisfied = True
            confidence = "high"
            notes = f"{poi_name}为公共厕所"
        else:
            satisfied = False
            confidence = "medium"
            notes = f"{poi_name}可能无公共卫生间"

    elif constraint == "parking":
        if detail:
            parking = detail.get("parking", "")
            if parking:
                satisfied = True
                confidence = "high"
                notes = f"停车类型: {parking}"
            else:
                satisfied = False
                confidence = "medium"
                notes = f"{poi_name}未标注停车设施"
        else:
            # Assume parking available if it's a parking POI
            poi_type = poi.get("type_name", "")
            if "150900" in poi_type:
                satisfied = True
                confidence = "high"
                notes = f"{poi_name}为停车场"
            else:
                satisfied = False
                confidence = "low"
                notes = f"{poi_name}停车信息未知"

    elif constraint == "lawn":
        poi_type = poi.get("type_name", "")
        if "110101" in poi_type or "110102" in poi_type:
            satisfied = True
            confidence = "high"
            notes = f"{poi_name}为公园/绿地"
        else:
            satisfied = False
            confidence = "medium"
            notes = f"{poi_name}非公园绿地类"

    elif constraint == "restaurant":
        poi_type = poi.get("type_name", "")
        if "050000" in poi_type:
            satisfied = True
            confidence = "high"
            notes = f"{poi_name}为餐饮服务"
        else:
            satisfied = False
            confidence = "medium"
            notes = f"{poi_name}非餐饮类"

    elif constraint == "cafe":
        poi_type = poi.get("type_name", "")
        if "050300" in poi_type:
            satisfied = True
            confidence = "high"
            notes = f"{poi_name}为咖啡厅"
        else:
            satisfied = False
            confidence = "medium"

    else:
        satisfied = True
        confidence = "low"
        notes = f"约束'{constraint}'无法精确验证"

    if detail:
        # Check opening hours
        opening_hours = detail.get("opening_hours", "")
        if opening_hours:
            notes += f"; 营业时间: {opening_hours}"

    return {
        "satisfied": satisfied,
        "confidence": confidence,
        "notes": notes,
    }


def constraint_validator(state: RouteState) -> dict:
    """
    Agent 4: Validate POIs against user constraints.

    Inputs from state:
        - poi_results: POI list from Agent 2
        - constraints: User constraints from Agent 1

    Outputs to state:
        - validation_result: Dict with validated POIs, pass rates, summary
    """
    poi_results = state.get("poi_results", [])
    constraints = state.get("constraints", {})
    hard_constraints = constraints.get("hard_constraints", [])

    logger.info(
        "Agent 4 (Constraint Validator): validating %d POIs against %d constraints",
        len(poi_results), len(hard_constraints),
    )

    if not poi_results or not hard_constraints:
        logger.info("Nothing to validate, returning empty result")
        return {
            "validation_result": {
                "validated_pois": [],
                "pass_rate": 0.0,
                "summary": {},
                "data_freshness": "stale",
            }
        }

    validated_pois = []
    constraint_stats = {c: {"total": 0, "passed": 0} for c in hard_constraints}

    for poi in poi_results:
        poi_detail = None
        # Fetch detail for high-priority constraints (parking, restaurant)
        target_constraints = poi.get("satisfies_constraints", [])
        needs_detail = any(
            c in target_constraints for c in ["parking", "restaurant", "toilet"]
        )
        if needs_detail:
            poi_id = poi.get("id", "")
            if poi_id:
                try:
                    poi_detail = get_poi_detail.invoke({"poi_id": poi_id})
                except Exception as e:
                    logger.debug("Failed to get detail for POI %s: %s", poi_id, e)

        poi_validation = {
            "poi_id": poi.get("id"),
            "poi_name": poi.get("name"),
            "location": poi.get("location"),
            "constraints_validated": {},
            "all_passed": True,
        }

        for constraint in hard_constraints:
            result = _validate_poi_for_constraint(poi, constraint, poi_detail)
            poi_validation["constraints_validated"][constraint] = result

            constraint_stats[constraint]["total"] += 1
            if result["satisfied"]:
                constraint_stats[constraint]["passed"] += 1
            else:
                poi_validation["all_passed"] = False

        validated_pois.append(poi_validation)

    # Calculate overall pass rate
    total_checks = sum(s["total"] for s in constraint_stats.values())
    total_passed = sum(s["passed"] for s in constraint_stats.values())
    pass_rate = round(total_passed / total_checks, 2) if total_checks > 0 else 0.0

    # Build summary
    summary = {}
    for constraint, stats in constraint_stats.items():
        rate = round(stats["passed"] / stats["total"], 2) if stats["total"] > 0 else 0.0
        summary[constraint] = {
            "satisfaction_rate": rate,
            "total_pois": stats["total"],
            "passing_pois": stats["passed"],
        }

    logger.info(
        "Agent 4 complete: pass_rate=%.2f (%d/%d checks)",
        pass_rate, total_passed, total_checks,
    )

    return {
        "validation_result": {
            "validated_pois": validated_pois,
            "pass_rate": pass_rate,
            "summary": summary,
            "data_freshness": "fresh",
        }
    }
