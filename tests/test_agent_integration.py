"""
tests/test_agent_integration.py
────────────────────────────────
Integration tests for the full TDD + Reflection Plan→Code→Test→Debug loop.
Uses monkeypatching/patching to replace LLM calls and Docker execution
so that tests run fast without external dependencies.
"""

import pytest
from unittest.mock import MagicMock, patch
from state import AgentState, TestResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

SIMPLE_SOLUTION = """
def add(a: int, b: int) -> int:
    return a + b
"""

SIMPLE_TESTS = """
from solution import add
def test_add():
    assert add(2, 3) == 5
"""

BROKEN_SOLUTION = """
def add(a: int, b: int) -> int:
    return a - b
"""

FIXED_SOLUTION = """
def add(a: int, b: int) -> int:
    return a + b
"""


def passing_docker_result() -> TestResult:
    return TestResult(passed=True, total=3, failed=0, errors=[], raw_json={})


def failing_docker_result() -> TestResult:
    return TestResult(
        passed=False, total=3, failed=1,
        errors=["test_add_positive: AssertionError: assert -1 == 5"],
        raw_json={}
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestAgentHappyPath:

    @patch("agents.planner._llm")
    @patch("agents.test_writer._llm")
    @patch("agents.coder._llm")
    @patch("agents.reviewer._llm")
    @patch("agents.tester.run_tests_in_docker")
    def test_succeeds_on_first_attempt(
        self, mock_docker, mock_reviewer, mock_coder, mock_testwriter, mock_planner
    ):
        """
        Agent succeeds on first run:
        Planner -> TestWriter -> Coder -> Reviewer (Approved) -> Tester (Pass) -> Done.
        """
        # Mock planner
        mock_planner.invoke.return_value = MagicMock(content="1. Write tests\n2. Write add")
        
        # Mock test writer
        mock_testwriter.invoke.return_value = MagicMock(
            content=f"```python:test_solution.py\n{SIMPLE_TESTS}\n```"
        )
        
        # Mock coder
        mock_coder.invoke.return_value = MagicMock(
            content=f"```python:solution.py\n{SIMPLE_SOLUTION}\n```"
        )
        
        # Mock static reviewer (Approved)
        mock_reviewer.invoke.return_value = MagicMock(content="STATUS: APPROVED")
        
        # Mock sandbox docker
        mock_docker.return_value = passing_docker_result()

        from graph import run_agent
        result = run_agent("Write an add(a, b) function", max_retries=3)

        assert result["success"] is True
        assert result["final_code"] is not None
        assert result["retry_count"] == 0
        assert result["error_message"] is None


class TestAgentReflectionLoop:

    @patch("agents.planner._llm")
    @patch("agents.test_writer._llm")
    @patch("agents.coder._llm")
    @patch("agents.reviewer._llm")
    @patch("agents.tester.run_tests_in_docker")
    def test_recovers_after_one_static_review_rejection(
        self, mock_docker, mock_reviewer, mock_coder, mock_testwriter, mock_planner
    ):
        """
        First coder draft fails static review, coder fixes it, second passes static review + tests.
        """
        mock_planner.invoke.return_value = MagicMock(content="1. TDD")
        mock_testwriter.invoke.return_value = MagicMock(
            content=f"```python:test_solution.py\n{SIMPLE_TESTS}\n```"
        )
        
        # First broken solution, then fixed solution
        mock_coder.invoke.side_effect = [
            MagicMock(content=f"```python:solution.py\n{BROKEN_SOLUTION}\n```"),
            MagicMock(content=f"```python:solution.py\n{FIXED_SOLUTION}\n```")
        ]

        # Reviewer: first rejects, then approves
        mock_reviewer.invoke.side_effect = [
            MagicMock(content="STATUS: REJECTED\nCRITIQUE:\n- Used subtraction instead of addition"),
            MagicMock(content="STATUS: APPROVED")
        ]

        # Docker succeeds once code passes to it
        mock_docker.return_value = passing_docker_result()

        from graph import run_agent
        result = run_agent("Write an add(a, b) function", max_retries=3)

        assert result["success"] is True
        # Static review loop incremented retry count
        assert result["retry_count"] == 1
        assert FIXED_SOLUTION.strip() in (result["final_code"] or "")
