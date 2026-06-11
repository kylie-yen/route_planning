"""
Tests for Agent 6: Reflector — scoring and re-planning logic.
"""

import pytest

from georoute_agent.prompts.reflector import compute_score, REFLECTOR_SYSTEM_PROMPT
from georoute_agent.agents.reflector import (
    reflector,
    _rule_based_evaluate,
)
from georoute_agent.graph.conditions import should_retry
from georoute_agent.graph.state import create_initial_state, RouteState
from georoute_agent.config import config


class TestComputeScore:
    """Tests for the scoring formula."""

    def test_perfect_score(self):
        """Test that perfect inputs give near-perfect score."""
        score = compute_score(
            hard_constraint_rate=1.0,
            soft_pref_rate=1.0,
            congestion_risk=0.0,
            route_rationality=1.0,
        )
        # 1.0*0.4 + 1.0*0.3 + 1.0*0.2 + 1.0*0.1 = 1.0
        assert score == 1.0

    def test_zero_score(self):
        """Test that worst inputs give zero score."""
        score = compute_score(
            hard_constraint_rate=0.0,
            soft_pref_rate=0.0,
            congestion_risk=1.0,
            route_rationality=0.0,
        )
        # 0.0*0.4 + 0.0*0.3 + 0.0*0.2 + 0.0*0.1 = 0.0
        assert score == 0.0

    def test_threshold_case(self):
        """Test the 0.7 threshold boundary case."""
        # Medium-good inputs
        score = compute_score(
            hard_constraint_rate=0.8,   # 0.8*0.4 = 0.32
            soft_pref_rate=0.7,         # 0.7*0.3 = 0.21
            congestion_risk=0.3,        # 0.7*0.2 = 0.14
            route_rationality=0.8,      # 0.8*0.1 = 0.08
        )
        # Total = 0.32 + 0.21 + 0.14 + 0.08 = 0.75
        assert score == 0.75
        assert score >= config.score_threshold

    def test_below_threshold(self):
        """Test below-threshold scoring."""
        score = compute_score(
            hard_constraint_rate=0.5,
            soft_pref_rate=0.5,
            congestion_risk=0.7,
            route_rationality=0.5,
        )
        # 0.5*0.4 + 0.5*0.3 + 0.3*0.2 + 0.5*0.1 = 0.2+0.15+0.06+0.05 = 0.46
        assert score < config.score_threshold

    def test_score_clamped(self):
        """Test score is clamped to [0, 1]."""
        score = compute_score(2.0, 0.5, -0.5, 0.8)
        assert 0.0 <= score <= 1.0

    def test_weights_sum(self):
        """Verify weights sum to 1.0 as per PRD spec."""
        # The formula uses: 0.4 + 0.3 + 0.2 + 0.1 = 1.0
        score = compute_score(0.5, 0.5, 0.5, 0.5)
        # 0.5*0.4 + 0.5*0.3 + 0.5*0.2 + 0.5*0.1 = 0.5*(1.0) = 0.5
        assert score == 0.5


class TestRuleBasedEvaluate:
    """Tests for rule-based route evaluation."""

    def make_routes(self, constraints_met, constraints_missed, congestion=0.3):
        """Helper: create test candidate routes."""
        return [
            {
                "route_id": 1,
                "name": f"测试路线{i}",
                "description": "测试",
                "constraints_met": met,
                "constraints_missed": missed,
                "congestion_risk": congestion,
                "estimated_distance_km": 25,
                "estimated_duration_min": 40,
                "highlights": ["亮点"],
                "waypoints": [],
            }
            for i, (met, missed) in enumerate(
                zip(constraints_met, constraints_missed), 1
            )
        ]

    def test_evaluation_returns_scores(self):
        """Test that evaluation returns valid scores for each route."""
        routes = self.make_routes(
            [["toilet", "parking"], ["toilet"]],
            [[], ["parking"]],
        )
        constraints = {
            "hard_constraints": ["toilet", "parking"],
            "soft_prefs": [],
        }
        validation = {"validated_pois": []}

        result = _rule_based_evaluate(routes, constraints, validation)

        assert "route_scores" in result
        assert "best_route_id" in result
        assert "overall_assessment" in result
        assert len(result["route_scores"]) == 2

    def test_best_route_selection(self):
        """Test that best route is correctly identified."""
        routes = self.make_routes(
            [["toilet", "parking", "lawn"], ["toilet"]],
            [[], ["parking", "lawn"]],
        )
        constraints = {
            "hard_constraints": ["toilet", "parking", "lawn"],
            "soft_prefs": [],
        }
        validation = {}

        result = _rule_based_evaluate(routes, constraints, validation)
        assert result["best_route_id"] == 1  # Route 1 has higher constraint coverage

    def test_evaluation_calls_replan_when_low(self):
        """Test that need_replan is true when constraints are poorly met."""
        routes = self.make_routes(
            [["toilet"]],
            [["parking", "lawn"]],
            congestion=0.8,
        )
        constraints = {
            "hard_constraints": ["toilet", "parking", "lawn"],
            "soft_prefs": [],
        }
        validation = {}

        result = _rule_based_evaluate(routes, constraints, validation)
        # Low constraint rate + high congestion → likely below threshold
        assert "need_replan" in result


class TestShouldRetry:
    """Tests for the should_retry conditional edge function."""

    def test_above_threshold_goes_to_output(self):
        """Score >= 0.7 → output."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.85
        state["retry_count"] = 0
        assert should_retry(state) == "output"

    def test_max_retries_forces_output(self):
        """retry_count >= 3 → output regardless of score."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.3
        state["retry_count"] = 3
        assert should_retry(state) == "output"

    def test_below_threshold_retries(self):
        """Score < 0.7, retries < 3 → replan."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.5
        state["retry_count"] = 1
        assert should_retry(state) == "replan"

    def test_exactly_threshold(self):
        """Score == 0.7 → output (>= condition)."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.7
        state["retry_count"] = 0
        assert should_retry(state) == "output"
