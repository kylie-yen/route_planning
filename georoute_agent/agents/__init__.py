"""
Agent node implementations for the LangGraph state machine.

7 Agents:
    1. intent_parser      — NL → structured constraints
    2. poi_searcher        — POI retrieval via Amap API
    3. traffic_analyzer    — Traffic prediction data
    4. constraint_validator — POI constraint validation
    5. route_planner       — Candidate route generation
    6. reflector           — Route scoring & re-plan trigger
    7. dialogue_manager    — Output formatting & multi-turn memory
"""
