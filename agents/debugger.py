"""
agents/debugger.py
──────────────────
DEBUGGER NODE
  Input  : state["code"], state["test_result"]
  Output : state["debug_notes"], state["retry_count"] (incremented)

Responsibility: analyse WHAT failed and WHY, then write actionable
debug_notes that the Coder will use on the next pass.
The Debugger does NOT write new code — it only diagnoses.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState
from llm import get_llm

_llm = get_llm()

SYSTEM_PROMPT = """You are a senior Python debugger. You receive:
1. The code that was written
2. The failing pytest test output (structured)

Your job: produce a SHORT, surgical debug report that tells the Coder exactly what to fix.

Format:
ROOT CAUSE:
<one sentence>

FAILING TESTS:
<list each failing test and the exact assertion/exception>

FIX INSTRUCTIONS:
<numbered list of concrete changes — be specific, reference line numbers if possible>

Do NOT rewrite the code yourself. Only diagnose.
"""


def debugger_node(state: AgentState) -> AgentState:
    """Analyse test failures and produce fix instructions."""

    test_result = state["test_result"]
    errors_text = "\n\n".join(test_result["errors"]) if test_result["errors"] else "No error details captured."

    human = (
        f"Code:\n```python\n{state['code']}\n```\n\n"
        f"Test summary: {test_result['total'] - test_result['failed']}/{test_result['total']} passed\n\n"
        f"Failure details:\n{errors_text}"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human),
    ]

    response = _llm.invoke(messages)
    debug_notes = response.content.strip()

    new_retry_count = state.get("retry_count", 0) + 1
    print(f"[DEBUGGER] Diagnosis complete (retry {new_retry_count}/{state['max_retries']})")

    return {**state, "debug_notes": debug_notes, "retry_count": new_retry_count}
