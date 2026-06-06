"""
api/server.py
─────────────
FastAPI wrapper around the LangGraph agent.
Serves an interactive dashboard UI at / and a REST API.

Endpoints:
  GET  /         — interactive dashboard UI
  POST /run      — submit a task, get back final code, tests + execution logs
  GET  /health   — liveness probe
"""

import os
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# Import graph lazily so the server starts even if LLM keys aren't set
from graph import run_agent, MAX_RETRIES
from llm import get_llm

app = FastAPI(
    title="LangGraph Multi-Agent Coding Assistant",
    description="Plan ➔ TestWriter ➔ Coder ➔ Reviewer ➔ Sandbox autonomous loop",
    version="1.1.0",
)


# ── Request / Response schemas ────────────────────────────────────────────────

class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, description="Natural-language task")
    max_retries: int = Field(default=MAX_RETRIES, ge=0, le=10)
    mode: Literal["auto", "python", "general"] = "auto"
    language: str = Field(default="auto", description="Preferred output language")


class TestResultSchema(BaseModel):
    passed: bool
    total: int
    failed: int
    errors: list[str]


class RunResponse(BaseModel):
    success: bool
    final_code: Optional[str]
    answer: Optional[str] = None
    plan: Optional[str]
    test_code: Optional[str]   # Pre-written TDD test suite
    test_result: Optional[TestResultSchema]
    retry_count: int
    error_message: Optional[str]
    elapsed_seconds: float
    mode: str
    language: str


GENERAL_SYSTEM_PROMPT = """You are a practical AI work assistant.
Solve the user's task directly. You can answer questions, explain concepts,
draft text, outline plans, reason through math, or provide code in any language
the user requests.

Rules:
- Do not force every task into Python.
- If code is requested, use the requested language; if no language is requested,
  choose the simplest useful format and say what you chose.
- Be concise, correct, and actionable.
"""


def _normalize_language(language: str) -> str:
    clean = (language or "auto").strip().lower()
    aliases = {
        "js": "javascript",
        "ts": "typescript",
        "py": "python",
        "c++": "cpp",
    }
    return aliases.get(clean, clean or "auto")


def _looks_like_python_coding_task(task: str, language: str = "auto") -> bool:
    text = task.lower()
    explanation_terms = (
        "explain", "describe", "what is", "how does", "why", "summarize",
        "draft", "write an email", "make notes", "plan",
    )
    if any(term in text for term in explanation_terms):
        return False

    if language not in ("auto", "python"):
        return False

    coding_terms = (
        "python", "function", "class", "pytest", "algorithm", "leetcode",
        "write code", "implement", "return", "list[", "def ", "debug code",
        "binary search", "sort", "array", "string", "dictionary",
    )
    return any(term in text for term in coding_terms)


def run_general_agent(task: str, language: str = "auto") -> str:
    llm = get_llm()
    language_instruction = (
        "No preferred programming or output language was selected."
        if language == "auto"
        else f"The user's preferred language or output format is: {language}."
    )
    response = llm.invoke([
        SystemMessage(content=GENERAL_SYSTEM_PROMPT),
        HumanMessage(content=f"{language_instruction}\n\nTask:\n{task}"),
    ])
    return response.content.strip()


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def home():
    """Serve the interactive dashboard UI."""
    index_file = Path(__file__).parent / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
    return index_file.read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "service": "langgraph-coding-agent"}


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest):
    """
    Submit a coding task to the multi-agent pipeline.
    Blocks until the agent loop completes (or hits max_retries).
    """
    t0 = time.perf_counter()
    language = _normalize_language(req.language)

    mode = req.mode
    if mode == "auto":
        mode = "python" if _looks_like_python_coding_task(req.task, language) else "general"

    if mode == "python" and language not in ("auto", "python"):
        mode = "general"

    if mode == "general":
        try:
            answer = run_general_agent(req.task, language)
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            return RunResponse(
                success=False,
                final_code=None,
                answer=None,
                plan=None,
                test_code=None,
                test_result=None,
                retry_count=0,
                error_message=f"General assistant failed: {exc}",
                elapsed_seconds=elapsed,
                mode=mode,
                language=language,
            )

        elapsed = round(time.perf_counter() - t0, 2)
        return RunResponse(
            success=True,
            final_code=None,
            answer=answer,
            plan="General assistant mode selected. The task was answered directly without Python generation or Docker sandbox tests.",
            test_code=None,
            test_result=None,
            retry_count=0,
            error_message=None,
            elapsed_seconds=elapsed,
            mode=mode,
            language=language,
        )

    try:
        state = run_agent(task=req.task, max_retries=req.max_retries)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed = round(time.perf_counter() - t0, 2)

    tr = None
    if state.get("test_result"):
        raw = state["test_result"]
        tr = TestResultSchema(
            passed=raw["passed"],
            total=raw["total"],
            failed=raw["failed"],
            errors=raw["errors"],
        )

    return RunResponse(
        success=state["success"],
        final_code=state.get("final_code"),
        answer=None,
        plan=state.get("plan"),
        test_code=state.get("test_code"),
        test_result=tr,
        retry_count=state.get("retry_count", 0),
        error_message=state.get("error_message"),
        elapsed_seconds=elapsed,
        mode=mode,
        language=language,
    )


# ── Dev server ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
    )
