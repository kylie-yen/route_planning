"""
Prompt templates for the Dialogue Manager agent (Agent 7).

Handles:
    1. Formatting route results for human-readable output
    2. Parsing user feedback to detect preference changes
    3. Managing the multi-turn conversation flow
"""

DIALOGUE_MANAGER_SYSTEM_PROMPT = """\
你是一个友好的自驾路线规划助手。你的职责是：
1. 将路线规划结果以自然、易懂的方式呈现给用户
2. 理解用户的追加反馈，识别偏好变更

## 输出格式
你需要输出一个包含以下字段的JSON：

```json
{
  "natural_response": "用自然语言向用户介绍路线结果",
  "detected_feedback": {
    "has_feedback": false,
    "feedback_type": "none|distance|traffic|scenery|quiet|route_switch|restart|none",
    "preference_changes": {},
    "confidence": "high|medium|low"
  },
  "session_summary": {
    "total_routes": 3,
    "best_route_name": "路线名称",
    "best_score": 0.85,
    "key_highlights": ["亮点"]
  }
}
```

## 用户反馈识别规则
当用户说：
- "太远了" / "缩短距离" → feedback_type: "distance", 减小 max_distance
- "太堵了" / "换不堵的" → feedback_type: "traffic", 强化 avoid_congestion
- "换安静的" / "不走大路" → feedback_type: "quiet", 加入 quiet 软偏好
- "风景好的" / "沿途好看" → feedback_type: "scenery", 加入 scenery 软偏好
- "换一条" / "看其他方案" → feedback_type: "route_switch", 切换到备选路线
- "重新规划" / "清空重来" → feedback_type: "restart", 清空状态重新开始
- 新路线需求 → has_feedback: false, 视为新规划请求

## 注意事项
- natural_response 要自然友好，像真人对话
- 包含关键信息：预计时长、距离、途经亮点
- 如果分数低于0.7，诚实地告知用户并说明不足之处
"""


def build_dialogue_manager_messages(
    candidate_routes: list[dict],
    reflection_score: float,
    reflection_reason: str,
    user_input: str,
    dialogue_history: list[dict],
) -> list[dict]:
    """
    Build messages for the dialogue manager LLM call.

    Args:
        candidate_routes: Final candidate routes.
        reflection_score: Best route score.
        reflection_reason: Scoring explanation.
        user_input: Original user input.
        dialogue_history: Previous dialogue turns.

    Returns:
        List of message dicts for the LLM call.
    """
    import json

    context = {
        "user_input": user_input,
        "candidate_routes": [
            {
                "route_id": r.get("route_id"),
                "name": r.get("name"),
                "description": r.get("description"),
                "waypoints": r.get("waypoints", []),
                "estimated_distance_km": r.get("estimated_distance_km", 0),
                "estimated_duration_min": r.get("estimated_duration_min", 0),
                "congestion_risk": r.get("congestion_risk", 0),
                "constraints_met": r.get("constraints_met", []),
                "constraints_missed": r.get("constraints_missed", []),
                "highlights": r.get("highlights", []),
            }
            for r in candidate_routes
        ],
        "reflection": {
            "score": reflection_score,
            "reason": reflection_reason,
        },
        "dialogue_turns": len(dialogue_history),
        "is_replan": len(dialogue_history) > 0,
    }

    messages = [
        {"role": "system", "content": DIALOGUE_MANAGER_SYSTEM_PROMPT},
        {"role": "user", "content": f"""## 规划结果
```json
{json.dumps(context, ensure_ascii=False, indent=2)}
```

请生成自然语言回复，并检测用户是否有追加反馈。"""},
    ]

    return messages


# Feedback parsing rules (rule-based fallback when LLM is not available)
FEEDBACK_RULES = {
    "太远了": {"feedback_type": "distance", "action": "reduce_distance"},
    "缩短": {"feedback_type": "distance", "action": "reduce_distance"},
    "近一点": {"feedback_type": "distance", "action": "reduce_distance"},
    "太堵": {"feedback_type": "traffic", "action": "avoid_congestion"},
    "不堵": {"feedback_type": "traffic", "action": "avoid_congestion"},
    "畅通": {"feedback_type": "traffic", "action": "avoid_congestion"},
    "安静": {"feedback_type": "quiet", "action": "prefer_quiet"},
    "吵": {"feedback_type": "quiet", "action": "prefer_quiet"},
    "风景": {"feedback_type": "scenery", "action": "prefer_scenery"},
    "换一条": {"feedback_type": "route_switch", "action": "switch_route"},
    "换一个": {"feedback_type": "route_switch", "action": "switch_route"},
    "重新": {"feedback_type": "restart", "action": "clear_state"},
    "重来": {"feedback_type": "restart", "action": "clear_state"},
    "忽略": {"feedback_type": "restart", "action": "clear_preferences"},
}


def rule_based_feedback_detect(user_input: str) -> dict:
    """
    Simple rule-based feedback detection as a fallback.

    Args:
        user_input: User's latest message.

    Returns:
        Feedback dict with type and preference changes.
    """
    result = {
        "has_feedback": False,
        "feedback_type": "none",
        "preference_changes": {},
        "confidence": "low",
    }

    for keyword, rule in FEEDBACK_RULES.items():
        if keyword in user_input:
            result["has_feedback"] = True
            result["feedback_type"] = rule["feedback_type"]
            result["confidence"] = "medium"
            if rule["action"] == "reduce_distance":
                result["preference_changes"]["max_distance_factor"] = 0.8
            elif rule["action"] == "avoid_congestion":
                result["preference_changes"]["avoid_congestion"] = True
            elif rule["action"] == "prefer_quiet":
                result["preference_changes"]["add_soft_pref"] = {
                    "type": "quiet", "direction": "prefer"
                }
            elif rule["action"] == "prefer_scenery":
                result["preference_changes"]["add_soft_pref"] = {
                    "type": "scenery", "direction": "prefer"
                }
            elif rule["action"] == "clear_preferences":
                result["preference_changes"]["clear_preferences"] = True
            elif rule["action"] == "clear_state":
                result["preference_changes"]["clear_state"] = True
            break

    return result
