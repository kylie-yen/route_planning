"""
Tests for LangGraph conditional edge functions.
"""

import pytest

from georoute_agent.graph.conditions import should_retry, has_feedback
from georoute_agent.graph.state import create_initial_state
from georoute_agent.config import config


class TestShouldRetry:
    """Comprehensive tests for should_retry conditional edge."""

    def test_score_above_threshold(self):
        """Score >= 0.7 should route to output."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.85
        state["retry_count"] = 0
        assert should_retry(state) == "output"

    def test_score_exactly_threshold(self):
        """Score == 0.7 should route to output."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.7
        state["retry_count"] = 0
        assert should_retry(state) == "output"

    def test_score_below_threshold_retry_available(self):
        """Score < 0.7 with retries < 3 should replan."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.5
        state["retry_count"] = 0
        assert should_retry(state) == "replan"

    def test_score_below_retry_2(self):
        """Score < 0.7, retry=2 should still replan."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.4
        state["retry_count"] = 2
        assert should_retry(state) == "replan"

    def test_max_retries_reached(self):
        """retry_count == 3 should force output."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.1
        state["retry_count"] = config.max_retries
        assert should_retry(state) == "output"

    def test_retries_exceeded(self):
        """retry_count > 3 should force output."""
        state = create_initial_state("test")
        state["reflection_score"] = 0.3
        state["retry_count"] = 5
        assert should_retry(state) == "output"


class TestHasFeedback:
    """Tests for has_feedback conditional edge."""

    def test_no_feedback_ends(self):
        """No feedback → end."""
        state = create_initial_state("test")
        state["final_output"] = {
            "feedback_detected": {"has_feedback": False},
        }
        assert has_feedback(state) == "end"

    def test_feedback_reprocess(self):
        """Feedback detected → reprocess."""
        state = create_initial_state("test")
        state["final_output"] = {
            "feedback_detected": {
                "has_feedback": True,
                "feedback_type": "distance",
            },
        }
        assert has_feedback(state) == "reprocess"

    def test_missing_final_output(self):
        """Missing final_output defaults to end."""
        state = create_initial_state("test")
        # final_output is empty dict by default
        assert has_feedback(state) == "end"
