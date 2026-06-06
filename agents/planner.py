"""
agents/planner.py
─────────────────
PLANNER NODE
  Input  : state["task"]
  Output : state["plan"]

Responsibility: break the task into a numbered implementation plan
that the Coder can follow step-by-step. Does NOT write code.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState
from llm import get_llm

_llm = get_llm()

SYSTEM_PROMPT = """You are a senior software architect. Your job is to produce a clear,
numbered implementation plan for a given coding task.

Rules:
- Output ONLY the plan — no code, no markdown fences
- Each step should be one concrete action (e.g. "Define function signature", "Handle edge case X")
- Keep it under 10 steps
- End with a step: "Write pytest tests covering happy path and at least 2 edge cases"
"""


def planner_node(state: AgentState) -> AgentState:
    """Generate a step-by-step plan from the task description."""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Task:\n{state['task']}")
    ]

    response = _llm.invoke(messages)
    plan = response.content.strip()

    print(f"\n[PLANNER] Plan generated ({len(plan.splitlines())} steps)")

    return {**state, "plan": plan}
