"""
agents/tester.py
────────────────
TESTER NODE
  Input  : state["code"], state["test_code"]
  Output : state["test_result"]

Responsibility: spin up the Docker sandbox, run pytest, and populate
test_result. Does NOT interpret failures — that is the Debugger's job.
"""

from state import AgentState
from sandbox.executor import run_tests_in_docker


def tester_node(state: AgentState) -> AgentState:
    """Execute tests inside Docker and record structured results."""

    code      = state.get("code", "")
    test_code = state.get("test_code", "")

    if not code:
        raise ValueError("[TESTER] No code to test — coder_node must run first")

    if not test_code:
        # Graceful fallback: synthesise a trivial import test so the loop can proceed
        test_code = (
            "def test_module_imports():\n"
            "    import solution  # noqa: F401\n"
        )
        print("[TESTER] Warning: no test_code found — using import-only smoke test")

    print("[TESTER] Running tests in Docker sandbox ...")
    result = run_tests_in_docker(code, test_code)

    return {**state, "test_result": result}
