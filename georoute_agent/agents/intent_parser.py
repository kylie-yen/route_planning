"""
Agent 1 · 意图解析 (Intent Parser)

Parses natural language input into structured constraints using LLM.
Extracts: time type, group features, hard constraints, soft preferences,
origin, destination, transport mode.

Fallback: rule-based parsing when LLM is unavailable.
"""

import copy
import json
import logging
import re
from typing import Any

from georoute_agent.config import config
from georoute_agent.graph.state import RouteState
from georoute_agent.prompts.intent_parser import (
    build_intent_parser_messages,
)

logger = logging.getLogger(__name__)

# Default intent when parsing fails
DEFAULT_INTENT = {
    "time": {"type": "any", "specific": None},
    "group": [],
    "hard_constraints": [],
    "soft_prefs": [],
    "origin": None,
    "destination": None,
    "transport_mode": "driving",
    "parse_confidence": "low",
}


def _call_llm(messages: list[dict]) -> dict:
    """
    Call the LLM with structured output expectation.

    Returns parsed JSON dict on success, or raises on failure.
    """
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=config.llm_model,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            temperature=config.llm_temperature,
            max_tokens=1000,
        )
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # Extract JSON from response
        content = content.strip()
        # Remove markdown code fences if present
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first line (```json or ```) and last line (```)
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        return json.loads(content)
    except Exception as e:
        logger.warning("LLM intent parsing failed: %s. Using fallback.", e)
        raise


def _rule_based_parse(user_input: str) -> dict:
    """
    Rule-based fallback intent parser.
    Extracts constraints using keyword matching.
    """
    result = copy.deepcopy(DEFAULT_INTENT)
    result["parse_confidence"] = "low"

    something_detected = False

    # Time detection
    if any(w in user_input for w in ["周末", "周六", "周日"]):
        result["time"] = {"type": "weekend", "specific": None}
        something_detected = True
    elif any(w in user_input for w in ["工作日", "上班", "周一", "周二", "周三", "周四", "周五"]):
        result["time"] = {"type": "weekday", "specific": None}
        something_detected = True
    elif any(w in user_input for w in ["假期", "节假日", "国庆", "春节"]):
        result["time"] = {"type": "holiday", "specific": None}
        something_detected = True

    # Time-specific detection (e.g., "8点", "下午3点")
    time_match = re.search(
        r"(\d{1,2})点|(\d{1,2}):(\d{2})", user_input
    )
    if time_match:
        hour = time_match.group(1) or time_match.group(2)
        result["time"]["specific"] = f"{int(hour):02d}:00"
        something_detected = True

    # Group detection
    if any(w in user_input for w in ["带娃", "孩子", "亲子", "儿童"]):
        result["group"].append("children")
        something_detected = True
    if any(w in user_input for w in ["老人", "老年", "爸妈", "父母"]):
        result["group"].append("elderly")
        something_detected = True
    if any(w in user_input for w in ["宠物", "狗", "猫"]):
        result["group"].append("pet")
        something_detected = True
    if any(w in user_input for w in ["商务", "出差", "会议"]):
        result["group"].append("business")
        something_detected = True

    # Hard constraints
    constraint_keywords = {
        "toilet": ["厕所", "洗手间", "卫生间"],
        "lawn": ["草坪", "草地", "绿地", "公园"],
        "parking": ["停车", "车位"],
        "restaurant": ["餐厅", "吃饭", "饭店", "美食"],
        "cafe": ["咖啡", "星巴克", "奶茶"],
        "gas_station": ["加油", "充电桩"],
        "scenic": ["风景", "景点", "景区"],
        "playground": ["游乐场", "游乐园", "乐园"],
        "convenience": ["便利店", "超市"],
    }
    for constraint, keywords in constraint_keywords.items():
        if any(kw in user_input for kw in keywords):
            result["hard_constraints"].append(constraint)
            something_detected = True

    # Soft preferences
    if any(w in user_input for w in ["不堵", "畅通", "避开拥堵"]):
        result["soft_prefs"].append(
            {"type": "traffic", "direction": "avoid_congestion"}
        )
        something_detected = True
    if any(w in user_input for w in ["安静", "清静"]):
        result["soft_prefs"].append(
            {"type": "quiet", "direction": "prefer"}
        )
        something_detected = True
    if any(w in user_input for w in ["风景好", "好看", "沿途风景"]):
        result["soft_prefs"].append(
            {"type": "scenery", "direction": "prefer"}
        )
        something_detected = True
    if any(w in user_input for w in ["慢速", "不走快速路", "舒适"]):
        result["soft_prefs"].append(
            {"type": "speed", "direction": "slow"}
        )
        something_detected = True

    # Transport mode
    if any(w in user_input for w in ["骑行", "骑自行车", "单车"]):
        result["transport_mode"] = "cycling"
        something_detected = True
    elif any(w in user_input for w in ["步行", "走路", "徒步"]):
        result["transport_mode"] = "walking"
        something_detected = True

    # Origin / Destination detection (e.g., "从A到B")
    od_match = re.search(r"从(.+?)(?:到|去|前往)(.+?)(?:的|$)", user_input)
    if od_match:
        origin = od_match.group(1).strip()
        destination = od_match.group(2).strip()
        if origin and len(origin) > 1:
            result["origin"] = origin
            something_detected = True
        if destination and len(destination) > 1:
            result["destination"] = destination
            something_detected = True

    if something_detected:
        result["parse_confidence"] = "medium"

    return result


def intent_parser(state: RouteState) -> dict:
    """
    Agent 1: Parse user natural language input into structured intent.

    Inputs from state:
        - user_input: Raw user text
        - user_memory: Historical user preferences (may be empty)
        - dialogue_history: Previous conversation turns

    Outputs to state:
        - user_intent: Structured intent dict
        - constraints: Hard constraints + soft preferences dict
        - parse_confidence: "high" | "medium" | "low"
    """
    user_input = state.get("user_input", "")
    dialogue_history = state.get("dialogue_history", [])
    user_memory = state.get("user_memory", {})

    logger.info("Agent 1 (Intent Parser): parsing input: %s", user_input[:100])

    # Try LLM-based parsing first
    intent = None
    try:
        messages = build_intent_parser_messages(
            user_input, dialogue_history, user_memory
        )
        intent = _call_llm(messages)
        logger.info("LLM intent parsed with confidence: %s", intent.get("parse_confidence"))
    except Exception:
        logger.info("Falling back to rule-based intent parser")
        intent = _rule_based_parse(user_input)

    # Fallback to defaults if all else fails
    if not intent or not isinstance(intent, dict):
        intent = dict(DEFAULT_INTENT)

    # Build normalized constraints dict
    constraints = {
        "hard_constraints": intent.get("hard_constraints", []),
        "soft_prefs": intent.get("soft_prefs", []),
        "time": intent.get("time", {"type": "any", "specific": None}),
        "transport_mode": intent.get("transport_mode", "driving"),
        "origin": intent.get("origin"),
        "destination": intent.get("destination"),
    }

    # Merge with user memory for missing fields
    if user_memory:
        if not constraints["origin"] and user_memory.get("common_origin"):
            constraints["origin"] = user_memory["common_origin"]
        if not constraints["destination"] and user_memory.get("common_destination"):
            constraints["destination"] = user_memory["common_destination"]

    parse_confidence = intent.get("parse_confidence", "medium")

    return {
        "user_intent": intent,
        "constraints": constraints,
        "parse_confidence": parse_confidence,
    }
