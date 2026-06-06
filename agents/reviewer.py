"""
agents/reviewer.py
──────────────────
REVIEWER / CRITIC NODE (Agentic Reflection)
  Input  : state["task"], state["plan"], state["code"], state["test_code"]
  Output : state["review_notes"]

Responsibility: statically analyze code + tests for bugs and mismatch,
acting as a gatekeeper before executing code in the Docker sandbox.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState
from llm import get_llm

_llm = get_llm()

SYSTEM_PROMPT = """You are a senior Lead Developer and Code Reviewer. Statically analyze the following implementation (solution.py) and test suite (test_solution.py).

Verify:
1. Python syntax is fully correct (no unclosed brackets, correct indentation).
2. Proper naming and imports (e.g. tests are importing the exact function names defined in the solution).
3. Logical soundness and edge-case coverage from the plan.
4. Correct type hints.

You MUST respond in EXACTLY one of these two formats, with no extra text:

--- FORMAT A: IF BUGS OR TYPOS ARE FOUND ---
STATUS: REJECTED
CRITIQUE:
- [Issue 1] Explanation of what is wrong (e.g. syntax error at line X or function name mismatch)
- [Issue 2] Logical flaw or omission

--- FORMAT B: IF CODE IS EXCELLENT & SOUND ---
STATUS: APPROVED
"""


def reviewer_node(state: AgentState) -> AgentState:
    """Statically review the code and tests (Reflection pattern)."""

    print("[CRITIC] Reviewing code and test suite statically...")

    human = (
        f"Original Task:\n{state['task']}\n\n"
        f"Plan:\n{state['plan']}\n\n"
        f"Solution code (solution.py):\n```python\n{state['code']}\n```\n\n"
        f"Test suite (test_solution.py):\n```python\n{state['test_code']}\n```"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human),
    ]

    response = _llm.invoke(messages)
    feedback = response.content.strip()

    if "STATUS: APPROVED" in feedback:
        print("✅ [CRITIC] Code statically approved!")
        return {**state, "review_notes": None}
    
    # Extract the critique details
    critique = feedback.replace("STATUS: REJECTED", "").replace("CRITIQUE:", "").strip()
    print("❌ [CRITIC] Code rejected by static review!")
    new_retry_count = state.get("retry_count", 0) + 1
    return {**state, "review_notes": critique, "retry_count": new_retry_count}
