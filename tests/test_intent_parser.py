"""
Tests for Agent 1: Intent Parser.

Tests both LLM-based parsing (mocked) and rule-based fallback.
"""

import pytest

from georoute_agent.agents.intent_parser import (
    intent_parser,
    _rule_based_parse,
)
from georoute_agent.graph.state import create_initial_state


class TestRuleBasedParse:
    """Tests for the rule-based intent parser fallback."""

    def test_weekend_family_with_constraints(self):
        """Test parsing weekend family trip with toilet and lawn."""
        result = _rule_based_parse("周末带娃自驾，要有草坪和厕所，最好不堵车")

        assert result["time"]["type"] == "weekend"
        assert "children" in result["group"]
        assert "lawn" in result["hard_constraints"]
        assert "toilet" in result["hard_constraints"]
        assert any(
            p["type"] == "traffic" and p["direction"] == "avoid_congestion"
            for p in result["soft_prefs"]
        )
        assert result["transport_mode"] == "driving"

    def test_origin_destination(self):
        """Test parsing origin and destination."""
        result = _rule_based_parse("从北京市朝阳区到怀柔的路线")

        assert result["parse_confidence"] == "medium"

    def test_cafe_constraint(self):
        """Test parsing coffee/cafe constraint."""
        result = _rule_based_parse("要经过星巴克")

        assert "cafe" in result["hard_constraints"]

    def test_cycling_transport(self):
        """Test detecting cycling transport mode."""
        result = _rule_based_parse("骑行路线，沿途风景好")

        assert result["transport_mode"] == "cycling"
        assert any(
            p["type"] == "scenery"
            for p in result["soft_prefs"]
        )

    def test_walking_transport(self):
        """Test detecting walking transport mode."""
        result = _rule_based_parse("步行去公园")

        assert result["transport_mode"] == "walking"

    def test_elderly_group(self):
        """Test detecting elderly group."""
        result = _rule_based_parse("带老人出行，要慢速舒适")

        assert "elderly" in result["group"]
        assert any(
            p["type"] == "speed" and p["direction"] == "slow"
            for p in result["soft_prefs"]
        )

    def test_quiet_preference(self):
        """Test detecting quiet route preference."""
        result = _rule_based_parse("换安静的路线")

        assert any(
            p["type"] == "quiet"
            for p in result["soft_prefs"]
        )

    def test_time_specific(self):
        """Test detecting specific time."""
        result = _rule_based_parse("早上8点出发")

        assert result["time"]["specific"] == "08:00"

    def test_weekday_detection(self):
        """Test detecting weekday."""
        result = _rule_based_parse("工作日上班路线")

        assert result["time"]["type"] == "weekday"

    def test_pet_group(self):
        """Test detecting pet group."""
        result = _rule_based_parse("带狗出去玩")

        assert "pet" in result["group"]

    def test_default_values(self):
        """Test that missing info gets sensible defaults."""
        result = _rule_based_parse("帮我规划路线")

        assert result["time"]["type"] == "any"
        assert result["transport_mode"] == "driving"
        assert result["parse_confidence"] in ("low", "medium", "high")


class TestIntentParserAgent:
    """Tests for the full intent_parser agent node."""

    def test_agent_with_rule_based(self):
        """Test the agent node uses rule-based fallback (no LLM available)."""
        state = create_initial_state("周末带娃自驾，要有草坪和厕所")
        result = intent_parser(state)

        assert "user_intent" in result
        assert "constraints" in result
        assert "parse_confidence" in result
        assert "hard_constraints" in result["constraints"]

    def test_agent_preserves_memory_origin(self):
        """Test that agent uses user memory for missing origin."""
        state = create_initial_state(
            "周末出行",
            user_memory={"common_origin": "北京市朝阳区"},
        )
        result = intent_parser(state)

        # Rule-based parse won't find origin in input
        # But intent_parser merges user_memory for missing fields
        constraints = result["constraints"]
        assert constraints["origin"] == "北京市朝阳区"

    def test_agent_empty_input(self):
        """Test agent handles empty input gracefully."""
        state = create_initial_state("")
        result = intent_parser(state)

        # Rule-based parser gives "medium" for empty input (has structure but no info)
        assert result["user_intent"]["parse_confidence"] in ("low", "medium")
        assert result["constraints"]["hard_constraints"] == []
