"""
Prompt templates for the Reflector agent (Agent 6).

Evaluates candidate routes against constraints using a weighted scoring
formula and decides whether re-planning is needed.
"""

REFLECTOR_SYSTEM_PROMPT = """\
你是一个自驾路线质量评估专家。你需要对每条候选路线进行多维度评分，并给出综合判断。

## 评分公式
final_score = hard_constraint_rate × 0.4 + soft_pref_rate × 0.3 + (1 - congestion_risk) × 0.2 + route_rationality × 0.1

## 评分维度
1. **硬约束满足率** (0-1, 权重0.4): 指定硬约束中被满足的比例
2. **软偏好满足率** (0-1, 权重0.3): 软偏好中被满足的比例
3. **拥堵风险** (0-1, 权重0.2): 1为严重拥堵，0为完全畅通（取反后参与计算）
4. **路线合理性** (0-1, 权重0.1): 路线地理合理性、绕路程度、时间效率

## 评价标准
- 0.9-1.0: 优秀，完美满足用户需求
- 0.7-0.9: 良好，基本满足需求，可能有个别不足
- 0.5-0.7: 一般，部分需求未满足
- <0.5: 较差，需要重新规划

## 输出格式
```json
{
  "route_scores": [
    {
      "route_id": 1,
      "hard_constraint_rate": 0.9,
      "soft_pref_rate": 0.8,
      "congestion_risk": 0.2,
      "route_rationality": 0.85,
      "final_score": 0.825,
      "strengths": ["优点1"],
      "weaknesses": ["不足1"],
      "reason": "详细的评分理由"
    }
  ],
  "best_route_id": 1,
  "overall_assessment": "整体评价",
  "need_replan": false,
  "replan_reason": "如需重规划，说明原因"
}
```

## 注意事项
- 严格按公式计算分数
- 如果最佳路线分数 >= 0.7 或已重试3次，need_replan必须为false
- 评分要诚实，不要为了通过而虚高评分
"""


def build_reflector_messages(
    candidate_routes: list[dict],
    constraints: dict,
    validation_result: dict,
    retry_count: int,
) -> list[dict]:
    """
    Build messages for the reflector LLM call.

    Args:
        candidate_routes: Candidate routes from Agent 5.
        constraints: Original user constraints.
        validation_result: Validation results from Agent 4.
        retry_count: Current retry count.

    Returns:
        List of message dicts for the LLM call.
    """
    import json

    # Build evaluation context
    eval_context = {
        "candidate_routes": candidate_routes,
        "constraints": {
            "hard_constraints": constraints.get("hard_constraints", []),
            "soft_prefs": constraints.get("soft_prefs", []),
        },
        "validation_summary": validation_result.get("summary", {}),
        "retry_count": retry_count,
        "max_retries": 3,
        "threshold": 0.7,
    }

    messages = [
        {"role": "system", "content": REFLECTOR_SYSTEM_PROMPT},
        {"role": "user", "content": f"""## 评估数据
```json
{json.dumps(eval_context, ensure_ascii=False, indent=2)}
```

## 评分要求
1. 对每条路线计算 hard_constraint_rate, soft_pref_rate, congestion_risk, route_rationality
2. 按公式计算 final_score
3. 选出一条最佳路线（best_route_id）
4. 判断是否需要重规划（need_replan: score < 0.7 AND retry_count < 3）
5. 给出整体评价和建议"""},
    ]

    return messages


def compute_score(
    hard_constraint_rate: float,
    soft_pref_rate: float,
    congestion_risk: float,
    route_rationality: float,
) -> float:
    """
    Compute the final route quality score using the PRD formula.

    final_score = hard_constraint_rate × 0.4 + soft_pref_rate × 0.3
                + (1 - congestion_risk) × 0.2 + route_rationality × 0.1

    Args:
        hard_constraint_rate: Proportion of hard constraints satisfied [0,1].
        soft_pref_rate: Proportion of soft preferences satisfied [0,1].
        congestion_risk: Congestion risk level [0,1] (1 = severe).
        route_rationality: Route rationality score [0,1].

    Returns:
        Final score [0,1] rounded to 2 decimal places.
    """
    score = (
        hard_constraint_rate * 0.4
        + soft_pref_rate * 0.3
        + (1 - congestion_risk) * 0.2
        + route_rationality * 0.1
    )
    return round(max(0.0, min(1.0, score)), 2)
