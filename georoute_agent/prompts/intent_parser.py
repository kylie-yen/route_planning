"""
Prompt templates for the Intent Parser agent (Agent 1).

Parses natural language input into a structured JSON intent object.
Uses few-shot prompting with JSON Schema output format.
"""

INTENT_PARSER_SYSTEM_PROMPT = """\
你是一个自驾路线规划的语义解析专家。你的任务是将用户的自然语言需求转换为结构化的JSON意图对象。

## 输出格式
你必须输出一个符合以下结构的JSON对象：

{
  "time": {
    "type": "weekday|weekend|holiday|specific|any",
    "specific": "具体时间段如08:00或null"
  },
  "group": ["children", "elderly", "pet", "business", "couple", "solo"],
  "hard_constraints": ["toilet", "lawn", "parking", "restaurant", ...],
  "soft_prefs": [
    {"type": "traffic", "direction": "avoid_congestion|prefer_smooth"},
    {"type": "scenery", "direction": "prefer"},
    {"type": "quiet", "direction": "prefer"},
    {"type": "distance", "direction": "short|medium|any"}
  ],
  "origin": "出发地或null",
  "destination": "目的地或null",
  "transport_mode": "driving|walking|cycling",
  "parse_confidence": "high|medium|low"
}

## 约束类型说明
硬约束 (hard_constraints) — 必须满足的设施或条件：
- toilet: 厕所/洗手间
- lawn: 草坪/绿地
- parking: 停车场/停车位
- restaurant: 餐厅/餐馆
- child_restaurant: 儿童餐厅/亲子餐厅
- cafe: 咖啡馆
- gas_station: 加油站
- scenic: 风景/景点
- playground: 游乐场
- convenience: 便利店
- rest_stop: 休息站/服务区

软偏好 (soft_prefs) — 尽量满足的偏好：
- traffic: 交通状况偏好
- scenery: 沿途风景
- quiet: 安静/舒适
- distance: 距离偏好
- speed: 速度偏好（慢速/快速）
- cost: 费用偏好（省钱/无所谓）

## 解析规则
1. 如果没有明确提到出发地/目的地，设为null
2. 如果没有明确提到出行时间类型，默认为"any"
3. 人群特征可以通过关键词推断：带娃→children，老人→elderly，宠物→pet
4. transport_mode默认"driving"，除非明确提到骑行/步行
5. parse_confidence：信息完整→high，部分缺失→medium，信息严重不足→low
"""

INTENT_PARSER_FEWSHOT_EXAMPLES = [
    {
        "input": "周末带娃自驾，要有草坪和厕所，最好不堵车",
        "output": {
            "time": {"type": "weekend", "specific": None},
            "group": ["children"],
            "hard_constraints": ["lawn", "toilet", "parking"],
            "soft_prefs": [
                {"type": "traffic", "direction": "avoid_congestion"}
            ],
            "origin": None,
            "destination": None,
            "transport_mode": "driving",
            "parse_confidence": "high",
        },
    },
    {
        "input": "帮我找一条从北京市朝阳区到怀柔的路线，沿途要有风景好的地方",
        "output": {
            "time": {"type": "any", "specific": None},
            "group": [],
            "hard_constraints": [],
            "soft_prefs": [
                {"type": "scenery", "direction": "prefer"}
            ],
            "origin": "北京市朝阳区",
            "destination": "怀柔",
            "transport_mode": "driving",
            "parse_confidence": "high",
        },
    },
    {
        "input": "太远了，缩短到30分钟内",
        "output": {
            "time": {"type": "any", "specific": None},
            "group": [],
            "hard_constraints": [],
            "soft_prefs": [
                {"type": "distance", "direction": "short"},
                {"type": "duration", "direction": "max_30min"}
            ],
            "origin": None,
            "destination": None,
            "transport_mode": "driving",
            "parse_confidence": "medium",
        },
    },
    {
        "input": "换安静的路线，不要走高速",
        "output": {
            "time": {"type": "any", "specific": None},
            "group": [],
            "hard_constraints": [],
            "soft_prefs": [
                {"type": "quiet", "direction": "prefer"},
                {"type": "highway", "direction": "avoid"}
            ],
            "origin": None,
            "destination": None,
            "transport_mode": "driving",
            "parse_confidence": "medium",
        },
    },
    {
        "input": "工作日早上8点从家出发去公司，要经过星巴克",
        "output": {
            "time": {"type": "weekday", "specific": "08:00"},
            "group": ["business"],
            "hard_constraints": ["cafe"],
            "soft_prefs": [],
            "origin": None,
            "destination": None,
            "transport_mode": "driving",
            "parse_confidence": "high",
        },
    },
]


def build_intent_parser_messages(
    user_input: str,
    dialogue_history: list[dict] = None,
    user_memory: dict = None,
) -> list[dict]:
    """
    Build the message list for the intent parser LLM call.

    Args:
        user_input: Raw user natural language input.
        dialogue_history: Previous dialogue turns for context.
        user_memory: User profile from long-term memory.

    Returns:
        List of message dicts for the LLM call.
    """
    messages = [
        {"role": "system", "content": INTENT_PARSER_SYSTEM_PROMPT},
    ]

    # Add few-shot examples
    for example in INTENT_PARSER_FEWSHOT_EXAMPLES:
        messages.append({
            "role": "user",
            "content": f"输入：{example['input']}",
        })
        messages.append({
            "role": "assistant",
            "content": f"```json\n{__import__('json').dumps(example['output'], ensure_ascii=False, indent=2)}\n```",
        })

    # Add memory context if available
    context_parts = []
    if user_memory and user_memory.get("preferences"):
        prefs = user_memory["preferences"]
        if prefs.get("common_origin"):
            context_parts.append(f"用户常用出发地：{prefs['common_origin']}")
        if prefs.get("common_destination"):
            context_parts.append(f"用户常用目的地：{prefs['common_destination']}")
        if prefs.get("preferred_transport"):
            context_parts.append(f"用户偏好出行方式：{prefs['preferred_transport']}")

    if dialogue_history:
        recent = dialogue_history[-3:]  # Last 3 turns
        for turn in recent:
            context_parts.append(f"[{turn['role']}]: {turn['content'][:200]}")

    if context_parts:
        context_text = "## 历史上下文\n" + "\n".join(context_parts)
        messages.append({"role": "system", "content": context_text})

    # Add current user input
    messages.append({
        "role": "user",
        "content": f"请解析以下用户输入：\n{user_input}",
    })

    return messages
