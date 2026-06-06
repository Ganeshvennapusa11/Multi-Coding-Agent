"""
agents/coder.py
───────────────
CODER NODE (TDD Developer)
  Input  : state["task"], state["plan"], state["test_code"], state["debug_notes"] (optional), state["review_notes"] (optional)
  Output : state["code"]

Responsibility:
  - First pass : write solution.py to satisfy pre-written test_solution.py
  - Re-code pass: fix issues diagnosed by either static Critic (review_notes) or dynamic Sandbox Debugger (debug_notes)
"""

from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState
from llm import get_llm

_llm = get_llm()

SYSTEM_PROMPT = """You are an expert Python engineer. You write clean, correct Python 3.11 code.
You are given a coding task, an implementation plan, and a pre-written pytest suite (test_solution.py).
Your job is to write the implementation (solution.py) that satisfies all the tests.

OUTPUT FORMAT — respond with EXACTLY one fenced block containing solution.py:

```python:solution.py
# your solution here
```

Rules for solution.py:
- Pure Python, no external libraries unless explicitly in the task
- Include type hints
- Keep it clean, robust, and handle all edge cases covered in the tests
"""

RECODE_SYSTEM_PROMPT = """You are an expert Python debugger and engineer.
The previous solution.py failed static code review or execution tests.
Use the feedback provided to fix the implementation. Do NOT change the test suite.

OUTPUT FORMAT — respond with EXACTLY one fenced block containing solution.py:

```python:solution.py
# fixed solution here
```
"""


def _parse_solution_block(raw: str) -> str:
    """Extract solution.py from the LLM response."""
    import re

    # Match ```python:solution.py ... ```
    pattern = r"```python:solution\.py\n(.*?)```"
    matches = re.findall(pattern, raw, re.DOTALL)
    if matches:
        return matches[0].strip()

    # Fallback: find any python code block
    blocks = re.findall(r"```python\n(.*?)```", raw, re.DOTALL)
    if blocks:
        return blocks[0].strip()

    # Absolute fallback: clean up any markdown fences and return clean string
    return raw.replace("```python", "").replace("```", "").strip()


def coder_node(state: AgentState) -> AgentState:
    """Write solution.py to satisfy the pre-written test suite."""

    is_recode = bool(state.get("debug_notes") or state.get("review_notes"))

    if is_recode:
        feedback = state.get("review_notes") or state.get("debug_notes") or ""
        system = RECODE_SYSTEM_PROMPT
        human = (
            f"Original task:\n{state['task']}\n\n"
            f"Implementation plan:\n{state['plan']}\n\n"
            f"Pre-written Tests:\n```python\n{state['test_code']}\n```\n\n"
            f"Broken solution.py:\n```python\n{state['code']}\n```\n\n"
            f"Failure Details / Feedback:\n{feedback}\n\n"
            f"Fix solution.py to pass all tests."
        )
        print(f"\n[CODER] Fixing code (attempt {state['retry_count'] + 1})")
    else:
        system = SYSTEM_PROMPT
        human = (
            f"Task:\n{state['task']}\n\n"
            f"Implementation plan:\n{state['plan']}\n\n"
            f"Pre-written Tests (test_solution.py):\n```python\n{state['test_code']}\n```"
        )
        print("\n[CODER] Implementing solution.py to satisfy test spec")

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=human)
    ]

    response = _llm.invoke(messages)
    code = _parse_solution_block(response.content)

    if not code:
        raise ValueError("[CODER] Failed to extract solution.py from LLM response")

    return {**state, "code": code}
