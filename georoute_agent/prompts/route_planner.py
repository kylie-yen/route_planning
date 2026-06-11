"""
Prompt templates for the Route Planner agent (Agent 5).

Synthesizes POI, traffic, and validation data to generate candidate routes
by selecting optimal waypoint combinations and calling the direction API.
"""

ROUTE_PLANNER_SYSTEM_PROMPT = """\
你是一个自驾路线规划专家。你需要根据以下数据综合推理，选择最优的途经点组合，生成3条候选路线。

## 输入数据
你会收到以下信息：
1. **用户约束**：硬约束列表和软偏好
2. **POI结果**：可选的兴趣点（名称、类型、坐标、评分、距离）
3. **交通数据**：各区域的拥堵指数
4. **约束验证结果**：各POI的约束满足情况

## 规划原则
1. **硬约束优先**：必须经过满足硬约束的POI（如厕所、草坪）
2. **拥堵规避**：尽量避开高拥堵区域（拥堵指数 > 0.6）
3. **路线合理性**：途经点应形成合理的地理路径，避免绕路
4. **多样性**：3条候选路线应各有侧重（最快、最舒适、最全面）

## 输出格式
你必须输出一个包含3条候选路线的JSON数组：

```json
[
  {
    "route_id": 1,
    "name": "路线名称（如"最快路线"）",
    "description": "路线简介",
    "waypoints": [
      {"name": "途经点名称", "lng": 116.xxx, "lat": 39.xxx, "reason": "选择原因"}
    ],
    "strategy": "fastest|comfortable|comprehensive",
    "estimated_distance_km": 25.0,
    "estimated_duration_min": 45,
    "congestion_risk": 0.3,
    "constraints_met": ["toilet", "lawn"],
    "constraints_missed": [],
    "highlights": ["亮点1", "亮点2"]
  }
]
```

## 路线策略说明
- fastest: 最短时间，优先避免拥堵，少绕路
- comfortable: 舒适优先，选择拥堵低、路况好的路线
- comprehensive: 综合优先，尽可能多地经过满足约束的POI
"""


def build_route_planner_messages(
    constraints: dict,
    poi_results: list[dict],
    traffic_data: dict,
    validation_result: dict,
    retry_count: int = 0,
) -> list[dict]:
    """
    Build messages for the route planner LLM call.

    Args:
        constraints: User constraints dict from Agent 1.
        poi_results: POI search results from Agent 2.
        traffic_data: Traffic data from Agent 3.
        validation_result: Validation results from Agent 4.
        retry_count: Current retry count (tighten constraints on retry).

    Returns:
        List of message dicts for the LLM call.
    """
    import json

    # Build a structured input summary
    input_summary = {
        "constraints": constraints,
        "poi_count": len(poi_results),
        "pois": [
            {
                "name": p.get("name"),
                "type": p.get("type_name"),
                "location": p.get("location"),
                "rating": p.get("rating"),
                "distance": p.get("distance"),
            }
            for p in poi_results[:20]  # Limit context size
        ],
        "traffic": {
            "congestion_index": traffic_data.get("congestion_index", 0.5),
            "description": traffic_data.get("description", "未知"),
            "affected_roads": len(traffic_data.get("roads", [])),
        },
        "validation": {
            "validated_count": len(validation_result.get("validated_pois", [])),
            "pass_rate": validation_result.get("pass_rate", 0.0),
        },
    }

    retry_instruction = ""
    if retry_count > 0:
        retry_instruction = f"""
## ⚠️ 重规划 (第{retry_count}次)
上一次路线得分未达标，请：
1. 调整途经点组合，更多覆盖不满足的约束
2. 降低拥堵风险
3. 尝试不同的路线策略
"""

    messages = [
        {"role": "system", "content": ROUTE_PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": f"""## 规划数据
```json
{json.dumps(input_summary, ensure_ascii=False, indent=2)}
```

{retry_instruction}

请根据以上数据生成3条候选路线。"""},
    ]

    return messages


ROUTE_PLANNER_DEFAULT_STRATEGIES = [
    {
        "route_id": 1,
        "name": "最快路线",
        "description": "优先时间效率，减少绕路",
        "strategy": "fastest",
    },
    {
        "route_id": 2,
        "name": "舒适路线",
        "description": "避开拥堵，路况平稳",
        "strategy": "comfortable",
    },
    {
        "route_id": 3,
        "name": "综合路线",
        "description": "兼顾效率与设施覆盖",
        "strategy": "comprehensive",
    },
]
