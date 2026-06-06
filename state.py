"""
state.py
────────
The single TypedDict that flows through every node in the graph.
All agents READ from and WRITE to this dict — no out-of-band communication.
"""

from __future__ import annotations
from typing import TypedDict, Optional, List


class TestResult(TypedDict):
    __test__ = False

    passed: bool
    total: int
    failed: int
    errors: List[str]          # list of failure messages from pytest-json-report
    raw_json: dict              # full pytest-json-report output for debugging


class AgentState(TypedDict):
    # ── Input ───────────────────────────────────────────────────────────────
    task: str                   # natural-language problem description

    # ── Planner output ──────────────────────────────────────────────────────
    plan: Optional[str]         # step-by-step implementation plan

    # ── Coder output ────────────────────────────────────────────────────────
    code: Optional[str]         # Python source (solution)
    test_code: Optional[str]    # pytest test file

    # ── Tester output ───────────────────────────────────────────────────────
    test_result: Optional[TestResult]

    # ── Debugger output ─────────────────────────────────────────────────────
    debug_notes: Optional[str]  # what the debugger diagnosed

    # ── Reviewer output ─────────────────────────────────────────────────────
    review_notes: Optional[str] # static critique of code and tests

    # ── Loop control ────────────────────────────────────────────────────────
    retry_count: int            # how many debug → re-code cycles have run
    max_retries: int            # ceiling (from config)

    # ── Final output ────────────────────────────────────────────────────────
    final_code: Optional[str]
    success: bool
    error_message: Optional[str]
