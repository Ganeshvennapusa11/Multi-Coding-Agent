# Developer Operations Assistant

[Live demo](https://developer-operations-assistant.onrender.com/) (free Render instance; AI mode uses your own Groq key).

A read-only engineering workbench for GitHub issue triage, log analysis,
regression test planning and release-note drafting. The active app is
`devops.app`, an evidence-based LangGraph workflow with numbered source lines,
structured reports and validation of evidence references. No generated code
is executed, and no repository changes happen automatically.

## Run the current app

```sh
pip install -r requirements-devops.txt
uvicorn devops.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Use local mode without a key, or copy `.env.example`
to `.env` and configure `GROQ_API_KEY` and optionally `DEVOPS_MODEL` before checking **Use AI provider**.
GitHub issue import uses read-only REST requests; a token is optional for
public repositories. To access private repositories, use narrowly scoped
read-only credentials and run only on a trusted local machine. This app is
not a multi-user deployment and does not include authentication.

## Hosted demo

Deploy `render.yaml` as a free Render Web Service (or use its build/start
commands). Do not set a shared Groq or GitHub secret on the public service.
Local preview works without credentials; hosted AI mode uses a visitor's
own Groq key for that request only. The application does not persist the key.
Only public GitHub issues are available on Render. The free instance can sleep
after inactivity. This is a demonstration, not a production multi-user service.
Public issue responses are cached for five minutes to avoid repeating GitHub
requests between Fetch and Analyze. If GitHub's anonymous quota is exhausted,
paste a short issue summary instead. Long inputs are bounded before model
generation, and the report identifies when evidence has been omitted.

### Four workflows

- Issue triage: import an issue by owner/repository and number, identify missing reproduction details, propose labels and follow-ups.
- Log analysis: extract error signals and propose diagnostic checks without claiming unverified root causes.
- Test plan: turn a change description into candidate regression scenarios, boundaries and failure cases.
- Release notes: organize a supplied change list into a reviewable draft. No publishing.

The graph collects and redacts common credential patterns, invokes either the
local deterministic preview or configured LLM, validates the report schema and
rejects unknown evidence IDs. Redaction is best-effort; remove confidential
inputs before sending to a model. Local mode does not pretend to be AI. Every
report is a draft for human review, and can be downloaded as plain text.

```sh
python -m pytest tests/test_devops.py
```

For a local container, use `docker build -f Dockerfile.devops -t devops-assistant .`
and `docker run --env-file .env -p 127.0.0.1:8000:8000 devops-assistant`.
The legacy Dockerfile is for the old coding sandbox only.

## Legacy coding assistant (reference only)

The original coding-agent implementation is preserved in the files below but
is not part of the current application. Its broad agent-creation UI is no
longer the recommended entry point.

A **Plan → Code → Test → Debug** agentic loop built with LangGraph.  
Generates Python code from natural language, tests it in a Docker sandbox, and self-corrects until all tests pass.

---

## Architecture

```
START
  │
  ▼
PLANNER  ──→  breaks task into numbered steps
  │
  ▼
CODER    ──→  writes solution.py + test_solution.py
  │
  ▼
TESTER   ──→  runs pytest inside Docker (sandboxed, no network, 10s timeout)
  │
  ▼
route_after_test  (add_conditional_edges)
  ├── ✅  pass     →  SUCCESS  →  END
  ├── 🔄  retry    →  DEBUGGER →  CODER →  TESTER  (loop)
  └── ❌  max retries  →  FAILURE  →  END
```

### Agent responsibilities

| Node | Input | Output |
|------|-------|--------|
| **Planner** | `task` | `plan` — numbered steps |
| **Coder** | `task`, `plan`, `debug_notes?` | `code`, `test_code` |
| **Tester** | `code`, `test_code` | `test_result` (structured) |
| **Debugger** | `code`, `test_result` | `debug_notes` — fix instructions |

All nodes communicate via a single **TypedDict** (`AgentState`) — no out-of-band state.

---

## Setup

```bash
# 1. Clone / enter project
cd langgraph-agent

# 2. Create virtualenv
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env — set GROQ_API_KEY and keep LLM_PROVIDER=groq

# 5. Make sure Docker is running
docker info
```

---

## Run the agent

### Direct Python

```python
from graph import run_agent

result = run_agent("""
    Write a function find_top_k(nums: list[int], k: int) -> list[int]
    that returns the k largest numbers in descending order.
    Handle empty list, k > len(nums), duplicates.
""")

print(result["success"])
print(result["final_code"])
```

### CLI

```bash
python graph.py
```

### FastAPI

```bash
uvicorn api.server:app --reload
# → http://localhost:8000/docs
```

**POST /run**
```json
{
  "task": "Write a binary search function with full edge case handling",
  "max_retries": 3
}
```

---

## Run tests

```bash
# Unit tests only (no LLM, no Docker)
pytest tests/test_graph_routing.py -v

# All tests (requires mocks — LLM/Docker calls are patched)
pytest -v
```

---

## Key technical decisions

| Decision | Choice | Why |
|----------|--------|-----|
| State management | `TypedDict` | Typed, serialisable, zero-overhead |
| Conditional routing | `add_conditional_edges` | Explicit named branches, easy to extend |
| Code execution | Docker (`network_disabled=True`, 10s timeout) | Isolation — generated code cannot call home or hang |
| Test output | `pytest-json-report` | Structured JSON → Debugger gets exact failure info, not raw stdout |
| LLM provider | Env-switchable (Groq / OpenAI / Anthropic / Gemini) | No vendor lock-in |

---

## File structure

```
langgraph-agent/
├── state.py                  # AgentState TypedDict
├── llm.py                    # LLM factory
├── graph.py                  # LangGraph definition + run_agent()
├── agents/
│   ├── planner.py            # Planner node
│   ├── coder.py              # Coder node (initial + re-code)
│   ├── tester.py             # Tester node
│   └── debugger.py           # Debugger node
├── sandbox/
│   └── executor.py           # Docker sandbox + pytest-json-report parser
├── api/
│   └── server.py             # FastAPI wrapper
├── tests/
│   ├── test_graph_routing.py      # Unit tests — routing logic
│   └── test_agent_integration.py  # Integration tests — full loop (mocked)
├── pytest.ini
├── requirements.txt
└── .env.example
```
