"""
agents/test_writer.py
─────────────────────
TEST WRITER NODE (Agentic TDD QA)
  Input  : state["task"], state["plan"]
  Output : state["test_code"]

Responsibility: write a comprehensive, rigorous pytest-compatible test suite
before the Coder writes a single line of solution code.
Does NOT write the solution.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState
from llm import get_llm

_llm = get_llm()

SYSTEM_PROMPT = """You are a senior QA Automation Engineer. Your job is to write a comprehensive, rigorous pytest suite (test_solution.py) based on a coding task and its implementation plan.

Your test suite must be ready to run and cover:
1. Happy paths (standard inputs)
2. Edge cases (empty lists, extreme limits, boundary values, zero, duplicates, negative numbers, etc.)
3. At least one exception or error-handling test (using `pytest.raises`)

OUTPUT FORMAT — respond with EXACTLY one fenced code block, nothing else:

```python:test_solution.py
# your pytest tests here
# Always import from the solution module like:
# from solution import function_name
```

Rules:
- Write pure Python using pytest (do not use unittest)
- Do NOT use mock libraries unless absolutely necessary (e.g. for pure network mock)
- Each test function must have a clear docstring explaining what it tests
- Import directly from `solution` (which will be written by the Coder next)
- Keep imports simple: `from solution import <name>`
"""


def test_writer_node(state: AgentState) -> AgentState:
    """Write test_solution.py first (TDD pattern)."""

    print("\n[QA] Writing independent test suite (TDD Spec)")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Task:\n{state['task']}\n\nPlan:\n{state['plan']}")
    ]

    response = _llm.invoke(messages)
    content = response.content.strip()

    # Parse test suite code block
    import re
    test_code = ""
    matches = re.findall(r"```python:test_solution\.py\n(.*?)```", content, re.DOTALL)
    if matches:
        test_code = matches[0].strip()
    else:
        # Fallback: find any python code block
        blocks = re.findall(r"```python\n(.*?)```", content, re.DOTALL)
        if blocks:
            test_code = blocks[0].strip()
        else:
            test_code = content.replace("```python", "").replace("```", "").strip()

    return {**state, "test_code": test_code}
