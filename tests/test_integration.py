"""
Integration tests for the full GeoRoute Agent pipeline.

These tests use mock objects to avoid real API calls while
verifying the full state machine flow.
"""

import pytest
from unittest.mock import patch, MagicMock

from georoute_agent.graph.state import create_initial_state
from georoute_agent.graph.conditions import should_retry


class TestFullPipeline:
    """Integration tests simulating the full pipeline flow."""

    def test_state_transitions_simulate_happy_path(self):
        """
        Simulate the complete happy-path state transitions:
        intent_parser → parallel → route_planner → reflector → dialogue_manager.
        """
        from georoute_agent.agents.intent_parser import _rule_based_parse

        # Simulate user input
        user_input = "周末带娃自驾，要有草坪和厕所"

        # Step 1: Create initial state
        state = create_initial_state(user_input, session_id="test_session")

        # Step 2: Intent parsing (use rule-based, no LLM needed)
        intent = _rule_based_parse(user_input)
        state.update({
            "user_intent": intent,
            "constraints": {
                "hard_constraints": intent["hard_constraints"],
                "soft_prefs": intent["soft_prefs"],
                "time": intent["time"],
                "transport_mode": intent["transport_mode"],
                "origin": intent.get("origin"),
                "destination": intent.get("destination"),
            },
            "parse_confidence": intent["parse_confidence"],
        })

        assert state["user_intent"]["time"]["type"] == "weekend"
        assert "children" in state["user_intent"]["group"]
        assert "lawn" in state["constraints"]["hard_constraints"]

        # Step 3: Simulate parallel agents output
        state["poi_results"] = [
            {
                "id": "poi_001",
                "name": "朝阳公园",
                "type_name": "110101",
                "location": "116.473,39.945",
                "lng": 116.473,
                "lat": 39.945,
                "satisfies_constraints": ["lawn", "toilet"],
                "data_freshness": "fresh",
            }
        ]
        state["traffic_data"] = {
            "status": "ok",
            "congestion_index": 0.25,
            "description": "交通畅通",
            "congestion_risk": "low",
        }
        state["validation_result"] = {
            "validated_pois": [],
            "pass_rate": 0.8,
            "summary": {},
        }

        # Step 4: Route planner output (simulated)
        state["candidate_routes"] = [
            {
                "route_id": 1,
                "name": "最快路线",
                "description": "优先时间效率",
                "strategy": "fastest",
                "waypoints": [{"name": "朝阳公园", "lng": 116.473, "lat": 39.945, "reason": "满足草坪+厕所"}],
                "estimated_distance_km": 15.0,
                "estimated_duration_min": 25,
                "congestion_risk": 0.25,
                "constraints_met": ["lawn", "toilet"],
                "constraints_missed": [],
                "highlights": ["朝阳公园"],
            },
            {
                "route_id": 2,
                "name": "舒适路线",
                "description": "避开拥堵",
                "strategy": "comfortable",
                "waypoints": [],
                "estimated_distance_km": 18.0,
                "estimated_duration_min": 30,
                "congestion_risk": 0.15,
                "constraints_met": ["lawn"],
                "constraints_missed": ["toilet"],
                "highlights": [],
            },
        ]

        # Step 5: Reflector — calculate score
        from georoute_agent.prompts.reflector import compute_score

        route1 = state["candidate_routes"][0]
        score = compute_score(
            hard_constraint_rate=len(route1["constraints_met"]) / 2,  # 2/2 = 1.0
            soft_pref_rate=0.8,
            congestion_risk=route1["congestion_risk"],
            route_rationality=0.85,
        )
        # 1.0*0.4 + 0.8*0.3 + 0.75*0.2 + 0.85*0.1 = 0.4+0.24+0.15+0.085 = 0.875
        state["reflection_score"] = score
        state["reflection_reason"] = "综合评分优秀"
        state["retry_count"] = 0

        # Step 6: Conditional edge check
        assert should_retry(state) == "output"  # Should proceed to output

        # Step 7: Dialogue manager (simulated)
        state["final_output"] = {
            "natural_response": "为您规划了2条周末亲子路线...",
            "candidate_routes": state["candidate_routes"],
            "best_score": score,
            "feedback_detected": {"has_feedback": False},
        }

        # Verify final state
        assert state["reflection_score"] >= 0.7
        assert len(state["candidate_routes"]) == 2
        assert state["final_output"]["best_score"] >= 0.7

    def test_retry_loop_simulation(self):
        """
        Simulate the re-planning loop:
        intent_parser → ... → route_planner → reflector (score < 0.7)
        → route_planner → reflector (score >= 0.7) → dialogue_manager
        """
        state = create_initial_state("test", session_id="test_retry")

        # First attempt: low score
        state["candidate_routes"] = [
            {
                "route_id": 1,
                "name": "路线1",
                "constraints_met": ["toilet"],
                "constraints_missed": ["lawn", "parking"],
                "congestion_risk": 0.6,
                "estimated_distance_km": 30,
                "estimated_duration_min": 50,
                "highlights": [],
                "waypoints": [],
            }
        ]
        state["reflection_score"] = 0.45
        state["retry_count"] = 1

        # Should trigger replan
        assert should_retry(state) == "replan"

        # Simulate re-plan: better route
        state["candidate_routes"] = [
            {
                "route_id": 1,
                "name": "优化路线",
                "constraints_met": ["toilet", "lawn", "parking"],
                "constraints_missed": [],
                "congestion_risk": 0.2,
                "estimated_distance_km": 20,
                "estimated_duration_min": 35,
                "highlights": ["设施齐全"],
                "waypoints": [],
            }
        ]
        state["reflection_score"] = 0.82
        state["retry_count"] = 1

        # Now should proceed to output
        assert should_retry(state) == "output"

    def test_max_retries_limit(self):
        """Test that after 3 retries, output is forced."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.3
        state["retry_count"] = 3
        state["candidate_routes"] = []

        assert should_retry(state) == "output"


class TestToolFunctions:
    """Integration-style tests for tool functions (without real API calls)."""

    def test_amap_poi_tool_no_api_key(self):
        """Test POI search tool handles missing API key gracefully."""
        try:
            from georoute_agent.tools.amap_poi import search_poi_around
        except ImportError:
            pytest.skip("langchain_core not installed")

        # Without a real API key, the tool should return empty list
        # (API returns error, tool handles it gracefully)
        results = search_poi_around.invoke({
            "location": "116.397,39.909",
            "poi_type": "110101",
        })
        # Should return empty list on API failure, not raise
        assert isinstance(results, list)

    def test_traffic_tool_fallback(self):
        """Test traffic tool handles errors gracefully."""
        try:
            from georoute_agent.tools.amap_traffic import get_traffic_status
        except ImportError:
            pytest.skip("langchain_core not installed")

        result = get_traffic_status.invoke({
            "rectangle": "116.3,39.8;116.5,39.95",
        })
        # Should return dict with status field
        assert isinstance(result, dict)
        assert "status" in result

    def test_weather_tool_fallback(self):
        """Test weather tool handles errors gracefully."""
        try:
            from georoute_agent.tools.amap_weather import get_weather
        except ImportError:
            pytest.skip("langchain_core not installed")

        result = get_weather.invoke({"city": "北京"})
        assert isinstance(result, dict)
        assert "status" in result


class TestConfig:
    """Tests for configuration defaults."""

    def test_score_threshold(self):
        """Test score threshold is set correctly."""
        from georoute_agent.config import config
        assert config.score_threshold == 0.7
        assert config.max_retries == 3
        assert config.max_candidate_routes == 3

    def test_constraint_mappings(self):
        """Test POI type mappings exist for common constraints."""
        from georoute_agent.config import config
        assert "toilet" in config.constraint_to_poi_types
        assert "parking" in config.constraint_to_poi_types
        assert "lawn" in config.constraint_to_poi_types
        assert "cafe" in config.constraint_to_poi_types
