"""
Tests for RouteState creation and validation.
"""

import pytest

from georoute_agent.graph.state import create_initial_state, RouteState


class TestCreateInitialState:
    """Tests for create_initial_state factory function."""

    def test_basic_state_creation(self):
        """Test that a basic state is created with correct defaults."""
        state = create_initial_state("周末带娃自驾")

        assert state["user_input"] == "周末带娃自驾"
        assert state["user_intent"] == {}
        assert state["constraints"] == {}
        assert state["poi_results"] == []
        assert state["traffic_data"] == {}
        assert state["validation_result"] == {}
        assert state["candidate_routes"] == []
        assert state["reflection_score"] == 0.0
        assert state["reflection_reason"] == ""
        assert state["retry_count"] == 0
        assert state["dialogue_history"] == []
        assert state["user_memory"] == {}
        assert state["final_output"] == {}
        assert state["session_id"] == "default"

    def test_state_with_session_id(self):
        """Test state creation with custom session ID."""
        state = create_initial_state("test input", session_id="abc123")
        assert state["session_id"] == "abc123"

    def test_state_with_user_id(self):
        """Test state creation with user ID."""
        state = create_initial_state("test input", user_id="user_001")
        assert state["user_id"] == "user_001"

    def test_state_with_memory(self):
        """Test state creation with pre-loaded user memory."""
        memory = {
            "preferences": {"common_origin": "北京市朝阳区"},
            "common_destination": "怀柔",
        }
        state = create_initial_state("test input", user_memory=memory)
        assert state["user_memory"]["preferences"]["common_origin"] == "北京市朝阳区"

    def test_state_with_dialogue_history(self):
        """Test state creation with existing dialogue history."""
        history = [
            {"role": "user", "content": "第一次规划"},
            {"role": "assistant", "content": "路线结果"},
        ]
        state = create_initial_state("test input", dialogue_history=history)
        assert len(state["dialogue_history"]) == 2

    def test_state_fields_are_mutable(self):
        """Test that state fields can be updated after creation."""
        state = create_initial_state("test input")
        state["reflection_score"] = 0.85
        state["retry_count"] = 2
        assert state["reflection_score"] == 0.85
        assert state["retry_count"] == 2

    def test_state_required_fields_present(self):
        """Test that all required fields from PRD spec are present."""
        required_fields = [
            "user_input", "user_intent", "constraints",
            "poi_results", "traffic_data", "validation_result",
            "candidate_routes", "reflection_score", "reflection_reason",
            "retry_count", "dialogue_history", "user_memory", "final_output",
        ]
        state = create_initial_state("test")
        for field in required_fields:
            assert field in state, f"Missing required field: {field}"

    def test_empty_input_handled(self):
        """Test that empty input is accepted (validation happens elsewhere)."""
        state = create_initial_state("")
        assert state["user_input"] == ""
        assert state["reflection_score"] == 0.0
