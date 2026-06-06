"""
tests/test_graph_routing.py
───────────────────────────
Unit tests for conditional routing logic — no LLM or Docker needed.
Tests: route_after_test and route_after_review decision functions.
"""

import pytest
from state import AgentState, TestResult
from graph import route_after_test, route_after_review


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_state(**overrides) -> AgentState:
    base: AgentState = {
        "task":          "test task",
        "plan":          None,
        "code":          None,
        "test_code":     None,
        "test_result":   None,
        "debug_notes":   None,
        "review_notes":  None,
        "retry_count":   0,
        "max_retries":   3,
        "final_code":    None,
        "success":       False,
        "error_message": None,
    }
    base.update(overrides)
    return base


def passing_result() -> TestResult:
    return TestResult(passed=True, total=5, failed=0, errors=[], raw_json={})


def failing_result(errors=None) -> TestResult:
    return TestResult(
        passed=False, total=5, failed=2,
        errors=errors or ["test_foo: AssertionError"],
        raw_json={}
    )


# ── route_after_review ────────────────────────────────────────────────────────

class TestRouteAfterReview:

    def test_routes_to_proceed_when_review_passes(self):
        """No review notes → proceed branch."""
        state = make_state(review_notes=None)
        assert route_after_review(state) == "proceed"

    def test_routes_to_retry_when_review_fails_and_retries_remain(self):
        """Review fails, retries remaining → retry branch."""
        state = make_state(review_notes="Missing imports", retry_count=0, max_retries=3)
        assert route_after_review(state) == "retry"

    def test_routes_to_fail_when_review_fails_and_retries_exhausted(self):
        """Review fails, retry count >= max_retries → fail branch."""
        state = make_state(review_notes="Indentation error", retry_count=3, max_retries=3)
        assert route_after_review(state) == "fail"


# ── route_after_test ──────────────────────────────────────────────────────────

class TestRouteAfterTest:

    def test_routes_to_success_when_all_tests_pass(self):
        """All tests pass → success branch."""
        state = make_state(test_result=passing_result())
        assert route_after_test(state) == "success"

    def test_routes_to_retry_on_first_failure(self):
        """First failure, retries remaining → retry branch."""
        state = make_state(test_result=failing_result(), retry_count=0, max_retries=3)
        assert route_after_test(state) == "retry"

    def test_routes_to_fail_when_max_retries_reached(self):
        """retry_count == max_retries → fail branch."""
        state = make_state(test_result=failing_result(), retry_count=3, max_retries=3)
        assert route_after_test(state) == "fail"

    def test_routes_to_fail_when_docker_is_unavailable(self):
        """Docker infrastructure failures should fail fast instead of retrying code."""
        state = make_state(
            test_result=TestResult(
                passed=False,
                total=0,
                failed=0,
                errors=["Docker is unavailable. Start Docker Desktop."],
                raw_json={},
            ),
            retry_count=0,
            max_retries=3,
        )
        assert route_after_test(state) == "fail"
