"""
GraphState (RouteState) TypedDict definition.

All Agent nodes share this state object. Each node reads relevant fields
and returns a partial dict with only the fields it modifies.
"""

from typing import TypedDict, Optional, Any


class RouteState(TypedDict, total=False):
    """
    Shared state for all nodes in the LangGraph route planning pipeline.

    Fields:
        user_input:      原始自然语言输入
        user_intent:     结构化意图 JSON (Agent 1 输出)
        constraints:     硬约束与软偏好分类 (Agent 1 输出)
        poi_results:     检索到的 POI 列表 (Agent 2 输出)
        traffic_data:    路段拥堵预测数据 (Agent 3 输出)
        validation_result: 约束验证通过情况 (Agent 4 输出)
        candidate_routes: 候选路线列表，最多3条 (Agent 5 输出)
        reflection_score: 最优路线综合评分 [0,1] (Agent 6 输出)
        reflection_reason: 评分依据的自然语言解释 (Agent 6 输出)
        retry_count:     重规划次数，上限3 (Agent 6 管理)
        dialogue_history: 多轮对话记录 (Agent 7 管理)
        user_memory:     从 Redis/PG 读取的用户画像
        final_output:    最终结构化输出对象 (Agent 7 输出)
        session_id:      会话标识
        user_id:         用户标识（可选，用于长期记忆）
        parse_confidence: 意图解析置信度
    """

    # Input
    user_input: str

    # Agent 1 output: Intent
    user_intent: dict
    constraints: dict
    parse_confidence: str

    # Agent 2 output: POI
    poi_results: list[dict]

    # Agent 3 output: Traffic
    traffic_data: dict

    # Agent 4 output: Validation
    validation_result: dict

    # Agent 5 output: Routes
    candidate_routes: list[dict]

    # Agent 6 output: Reflection
    reflection_score: float
    reflection_reason: str
    retry_count: int

    # Agent 7: Dialogue & Memory
    dialogue_history: list[dict]
    user_memory: dict
    final_output: dict

    # Session metadata
    session_id: str
    user_id: Optional[str]


def create_initial_state(
    user_input: str,
    session_id: str = "default",
    user_id: Optional[str] = None,
    user_memory: Optional[dict] = None,
    dialogue_history: Optional[list[dict]] = None,
) -> RouteState:
    """
    Create the initial RouteState from user input.

    Args:
        user_input: Raw natural language input from the user.
        session_id: Session identifier for short-term memory.
        user_id: Optional user identifier for long-term memory.
        user_memory: Pre-loaded user profile from memory layer.
        dialogue_history: Previous dialogue turns.

    Returns:
        A RouteState dict ready for the LangGraph pipeline.
    """
    return RouteState(
        user_input=user_input,
        user_intent={},
        constraints={},
        parse_confidence="medium",
        poi_results=[],
        traffic_data={},
        validation_result={},
        candidate_routes=[],
        reflection_score=0.0,
        reflection_reason="",
        retry_count=0,
        dialogue_history=dialogue_history or [],
        user_memory=user_memory or {},
        final_output={},
        session_id=session_id,
        user_id=user_id,
    )
