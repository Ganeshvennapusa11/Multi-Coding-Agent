"""
graph.py
────────
LANGGRAPH GRAPH DEFINITION

Full TDD + Reflection flow:
                          ┌─────────┐
                          │  START  │
                          └────┬────┘
                               │
                          ┌────▼────┐
                          │ PLANNER │
                          └────┬────┘
                               │
                          ┌────▼────────┐
                          │ TEST WRITER │ (Agentic TDD spec writer)
                          └────┬────────┘
                               │
                          ┌────▼────┐
  ┌──────────────────────►│  CODER  │◄──────────────────┐
  │                       └────┬────┘                   │
  │                            │                        │
  │                       ┌────▼─────┐                  │
  │                       │ REVIEWER │                  │
  │                       └────┬─────┘                  │
  │                            │                        │
  │                 route_after_review (cond edge)      │
  │                  ├── ❌ retry   ────────────────────┤
  │                  ├── ❌ fail    ──→ [FAILURE]       │
  │                  └── ✅ proceed ──┐                  │
  │                                   │                  │
  │                               ┌───▼────┐             │
  │                               │ TESTER │             │
  │                               └───┬────┘             │
  │                                   │                  │
  │                        route_after_test (cond edge)  │
  │                         ├── ✅ pass  ──→ [SUCCESS]   │
  │                         ├── 🔄 retry ──→ [DEBUGGER] ─┘
  │                         └── ❌ fail  ──→ [FAILURE]
"""

import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from state import AgentState
from agents.planner     import planner_node
from agents.test_writer import test_writer_node
from agents.coder       import coder_node
from agents.reviewer    import reviewer_node
from agents.tester      import tester_node
from agents.debugger    import debugger_node

load_dotenv()
MAX_RETRIES = int(os.getenv("MAX_DEBUG_RETRIES", "3"))


# ── Terminal nodes ─────────────────────────────────────────────────────────────

def success_node(state: AgentState) -> AgentState:
    print("\n✅ [GRAPH] All tests passed — finalising code")
    return {**state, "final_code": state["code"], "success": True, "error_message": None}


def failure_node(state: AgentState) -> AgentState:
    print(f"\n❌ [GRAPH] Max retries ({state['max_retries']}) reached — giving up")
    errors = []
    if state.get("test_result"):
        errors = state["test_result"]["errors"]
    elif state.get("review_notes"):
        errors = [state["review_notes"]]
    
    return {
        **state,
        "final_code": state.get("code"),
        "success": False,
        "error_message": f"Failed after {state['max_retries']} retries.\n" + "\n".join(errors[:3]),
    }


# ── Conditional routing ────────────────────────────────────────────────────────

def route_after_review(state: AgentState) -> str:
    """
    Called by add_conditional_edges after the reviewer node.
    Routes to 'proceed' (tester), 'retry' (coder), or 'fail' (failure node).
    """
    review_notes = state.get("review_notes")

    # If static code review passed, proceed to execution
    if not review_notes:
        return "proceed"

    # If static review failed and we hit max retries, fail
    if state.get("retry_count", 0) >= state.get("max_retries", MAX_RETRIES):
        return "fail"

    return "retry"


def route_after_test(state: AgentState) -> str:
    """
    Called by add_conditional_edges after the tester node.
    Routes to 'success', 'retry' (debugger), or 'fail' (failure node).
    """
    test_result = state.get("test_result")

    if test_result and test_result["passed"]:
        return "success"

    if test_result and test_result["total"] == 0:
        errors = test_result.get("errors", [])
        if errors and errors[0].startswith("Docker is unavailable"):
            return "fail"

    if state.get("retry_count", 0) >= state.get("max_retries", MAX_RETRIES):
        return "fail"

    return "retry"


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("planner",     planner_node)
    graph.add_node("test_writer", test_writer_node)
    graph.add_node("coder",       coder_node)
    graph.add_node("reviewer",    reviewer_node)
    graph.add_node("tester",      tester_node)
    graph.add_node("debugger",    debugger_node)
    graph.add_node("success",     success_node)
    graph.add_node("failure",     failure_node)

    # Linear edges
    graph.set_entry_point("planner")
    graph.add_edge("planner",     "test_writer")
    graph.add_edge("test_writer", "coder")
    graph.add_edge("coder",       "reviewer")
    graph.add_edge("debugger",    "coder")   # debugger -> recode cycle

    # Terminal edges
    graph.add_edge("success", END)
    graph.add_edge("failure", END)

    # Conditional routing after static reviewer (Reflection)
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "proceed": "tester",
            "retry":   "coder",
            "fail":    "failure",
        }
    )

    # Conditional routing after dynamic tester (Sandbox execution)
    graph.add_conditional_edges(
        "tester",
        route_after_test,
        {
            "success": "success",
            "retry":   "debugger",
            "fail":    "failure",
        }
    )

    return graph.compile()


# ── Public run function ────────────────────────────────────────────────────────

def run_agent(task: str, max_retries: int = MAX_RETRIES) -> AgentState:
    """
    Entry point. Pass a natural-language coding task and get back
    the final AgentState with .final_code and .success.
    """
    initial_state: AgentState = {
        "task":          task,
        "plan":          None,
        "code":          None,
        "test_code":     None,
        "test_result":   None,
        "debug_notes":   None,
        "review_notes":  None,
        "retry_count":   0,
        "max_retries":   max_retries,
        "final_code":    None,
        "success":       False,
        "error_message": None,
    }

    try:
        compiled = build_graph()
        final_state = compiled.invoke(initial_state)
    except Exception as exc:
        return {
            **initial_state,
            "success": False,
            "error_message": f"Agent execution failed: {exc}",
        }

    return final_state


if __name__ == "__main__":
    task = """
    Write a Python function `find_top_k(nums: list[int], k: int) -> list[int]`
    that returns the k largest numbers from nums in descending order.
    Handle: empty list, k > len(nums), negative numbers, duplicates.
    """

    result = run_agent(task)

    print("\n" + "="*60)
    print("FINAL RESULT")
    print("="*60)
    print(f"Success: {result['success']}")
    if result["error_message"]:
        print(f"Error:   {result['error_message']}")
    print("\n--- Final Code ---")
    print(result["final_code"] or "(none)")
