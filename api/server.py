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
import json
import time
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# Import graph lazily so the server starts even if LLM keys aren't set
from graph import run_agent, MAX_RETRIES
from llm import get_llm

app = FastAPI(
    title="AgentForge Studio",
    description="AI Agent Creator for blueprints, workflows, prompt packs, starter code, and Python verification",
    version="2.0.0",
)


# ── Request / Response schemas ────────────────────────────────────────────────

class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, description="Natural-language task")
    max_retries: int = Field(default=MAX_RETRIES, ge=0, le=10)
    mode: Literal[
        "auto",
        "blueprint",
        "workflow",
        "prompts",
        "code",
        "review",
        "python",
        "architecture",
        "general",
    ] = "auto"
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
    task_type: str = "general"
    quality_review: Optional[str] = None


GENERAL_SYSTEM_PROMPT = """You are AgentForge Studio, an implementation-focused AI agent creator.
Your job is to convert problem statements into complete, buildable AI agent designs and starter implementation artifacts.

Core rules:
- Treat the user request as an agent-building request unless it is clearly a simple Python verification task.
- Produce build-ready artifacts, not generic advice.
- Make every artifact specific to the user's domain and problem statement.
- Include concrete modules, state schemas, tools, prompts, APIs, data models, routing logic, error handling, and evaluation criteria.
- Name actual nodes, fields, endpoints, scoring rubrics, tool contracts, and handoff conditions.
- Avoid placeholder-only sections such as "use NLP", "add ML", "analyze data", or "integrate APIs" unless you explain exactly what data flows through them.
- If code is requested, generate coherent starter code in the preferred language or stack.
- For Python AI agents, default to FastAPI + LangGraph + Pydantic. Do not use Flask unless the user explicitly asks for Flask.
- If the request is underspecified, make conservative assumptions and list them.
- Keep outputs structured, practical, and directly usable by a developer.
"""

QUALITY_REVIEW_SYSTEM_PROMPT = """You are a strict answer-quality reviewer.
Improve the draft answer for accuracy, implementability, structure, and completeness.

Rules:
- Preserve the user's requested language and task intent.
- Remove generic filler.
- Add missing implementation details, edge cases, and reliability notes.
- Replace broad module names with domain-specific nodes, schemas, prompts, endpoints, and evaluation checks.
- Ensure every workflow node has inputs, processing logic, outputs, failure handling, and next-route conditions.
- Do not invent unsupported facts.
- If the draft uses Flask for a Python AI-agent starter implementation, rewrite it to FastAPI + LangGraph unless the user explicitly requested Flask.
- Ensure generated agent code includes state, nodes, edges, routes, and non-empty tool stubs.
- Return only the improved final answer.
"""

SUPPORTED_GENERAL_LANGUAGES = {
    "javascript",
    "typescript",
    "java",
    "cpp",
    "c",
    "csharp",
    "sql",
    "html-css",
    "go",
    "rust",
    "php",
    "ruby",
    "kotlin",
    "swift",
}

TASK_TEMPLATES = {
    "agent-blueprint": """Generate a complete AI Agent Blueprint:
1. Agent Goal and Scope
2. Target Users and Core Use Cases
3. Required Inputs and Generated Outputs
4. Agent Roles / Nodes
5. Tools and External Integrations
6. Memory and Retrieval Strategy
7. State Schema
8. End-to-End Workflow
9. API Endpoints
10. Data Model
11. Reliability, Security, and Privacy Controls
12. Evaluation Metrics
13. Implementation Roadmap
14. Future Upgrades

Specificity requirements:
- Every node must include input fields, output fields, success criteria, and fallback behavior.
- Every API endpoint must include method, path, request body, response body, and validation.
- Every data model must include field names and why they are needed.
- Include at least one sample end-to-end run for the user's exact problem.""",
    "langgraph-workflow": """Generate a LangGraph Workflow Design:
1. Agent State TypedDict / Schema
2. Nodes and Responsibilities
3. Edges and Conditional Routing
4. Retry / Review / Failure Logic
5. Tool Contracts
6. Prompt Inputs and Outputs Per Node
7. Persistence / Memory Strategy
8. Observability and Logs
9. Mermaid Diagram
10. Implementation Skeleton

Specificity requirements:
- Use domain-specific node names, not generic names like analyzer_1.
- For each node, list state keys read, state keys written, tool calls, and route decision.
- Include conditional edges for low-confidence, missing-input, unsafe-output, and success paths.""",
    "prompt-pack": """Generate a Prompt Pack:
1. System Prompt
2. Planner Prompt
3. Tool-Use Prompt
4. Analyzer Prompt
5. Generator Prompt
6. Reviewer / Evaluator Prompt
7. Error Recovery Prompt
8. Output Format Contracts
9. Guardrails
10. Test Prompts

Specificity requirements:
- Prompts must contain concrete variables and output JSON/Markdown contracts.
- Include bad-output examples and reviewer checks for the user's domain.
- Include at least five test prompts that stress missing data, conflicting data, and edge cases.""",
    "starter-code": """Generate Starter Implementation:
1. Recommended Project Structure
2. Dependency List
3. Core State Schema
4. LangGraph StateGraph Code
5. Agent Node Functions
6. Tool Stubs
7. FastAPI Routes
8. Pydantic Request / Response Schemas
9. Minimal UI Contract
10. Test Skeleton
11. Run Instructions
12. Extension Points

Hard requirements:
- Use FastAPI, not Flask.
- Use LangGraph StateGraph with explicit nodes and edges.
- Include a TypedDict or Pydantic state schema.
- Include at least one FastAPI route that invokes the compiled graph.
- Include code that is coherent enough to adapt, not empty placeholder arrays.
- Include domain-specific tool stubs and sample request/response payloads.""",
    "design-review": """Generate a Design Review:
1. Current Understanding
2. Missing Requirements
3. Architecture Risks
4. Data and Privacy Risks
5. Reliability Risks
6. Evaluation Gaps
7. Suggested Improvements
8. Prioritized Fix List
9. Better Final Architecture""",
    "ai-agent": """Use this AI-agent response template:
1. Problem Understanding
2. Expected Inputs and Outputs
3. End-to-End Agent Workflow
4. Agent Roles / Modules
5. Tooling, Retrieval, Memory, and Orchestration
6. Data Model / Schemas
7. Prompting and Evaluation Strategy
8. Implementation Plan
9. Failure Modes and Reliability Controls
10. Future Upgrades""",
    "research-analysis": """Use this research-analysis response template:
1. Problem Understanding
2. PDF/Text Ingestion Workflow
3. Metadata and Section Extraction
4. Summary Generation
5. Methodology Analysis
6. Multi-Paper Comparison Table Design
7. Implementation Suggestions Engine
8. Recommended Tech Stack
9. Evaluation Metrics
10. Future Upgrades""",
    "web-app": """Use this web-app response template:
1. Product Goal
2. User Roles and Core Workflows
3. Pages / Screens
4. Backend APIs
5. Data Model
6. Frontend Components
7. Security, Validation, and Error Handling
8. Implementation Plan
9. Testing Plan
10. Future Upgrades""",
    "ml-project": """Use this ML-project response template:
1. Problem Definition
2. Data Requirements
3. Preprocessing Pipeline
4. Model Approach
5. Training and Evaluation
6. Deployment Architecture
7. Monitoring and Drift Handling
8. Implementation Plan
9. Risks and Limitations
10. Future Upgrades""",
    "placement-prep": """Use this placement-prep agent response template:
1. Problem Understanding
2. Student Inputs and Platform Outputs
3. Student Journey / End-to-End Workflow
4. Agent Modules
5. Resume Analysis Rubric
6. DSA Recommendation Logic
7. Mock Interview Generation and Evaluation
8. Progress Tracking Metrics
9. Data Models and API Endpoints
10. Implementation Plan
11. Reliability, Privacy, and Anti-Hallucination Controls
12. Future Upgrades""",
    "coding-question": """Use this coding-question response template:
1. Approach
2. Code
3. Example Usage
4. Complexity / Edge Cases
5. Tests or Test Cases""",
    "general": """Use a concise, structured answer with practical next steps.""",
}

DOMAIN_SPECIFICITY_GUIDES = {
    "placement-prep": """Domain-specific requirements for a placement-preparation agent:
- Include resume_parser, profile_normalizer, readiness_scorer, dsa_gap_analyzer, interview_generator, interview_evaluator, weekly_plan_builder, and progress_tracker nodes.
- Define resume fields such as skills, projects, education, experience, achievements, target_roles, coding_profiles, and missing_keywords.
- Include scoring rubrics for resume quality, DSA readiness, project readiness, communication readiness, and role fit.
- Include API endpoints for resume upload, role selection, roadmap generation, mock interview session, answer evaluation, weekly plan, and progress update.
- Include privacy controls for uploaded resumes and interview history.""",
    "research-analysis": """Domain-specific requirements for a research-paper analysis agent:
- Include pdf_ingestor, section_segmenter, metadata_extractor, contribution_mapper, methodology_analyzer, evidence_extractor, comparison_builder, implementation_advisor, and citation_checker nodes.
- Define schemas for paper metadata, extracted sections, methods, datasets, metrics, limitations, related work, and comparison rows.
- Include handling for scanned PDFs, missing abstracts, equations/tables, citation ambiguity, and low extraction confidence.
- Include outputs for summary, methodology critique, comparison table, implementation plan, limitations, and reproducibility checklist.""",
    "ai-agent": """Domain-specific requirements for a general AI-agent creator:
- Include problem_intake, requirement_classifier, tool_selector, state_designer, workflow_planner, prompt_builder, evaluator, and deployment_planner nodes.
- Define explicit state keys for user_goal, constraints, inputs, outputs, tools, memory, risks, test_cases, and artifacts.
- Include orchestration, memory, retrieval, tool-use, evaluator, retry, and human-review decisions.""",
    "web-app": """Domain-specific requirements for a web-app project:
- Include user roles, primary screens, backend routes, database tables, validation rules, auth boundaries, and error states.
- Include loading, empty, success, and failure states for core workflows.
- Include security controls for authentication, authorization, input validation, rate limiting, and file handling where relevant.""",
    "ml-project": """Domain-specific requirements for an ML project:
- Include data ingestion, validation, preprocessing, feature engineering, training, evaluation, deployment, monitoring, and drift detection.
- Define dataset schema, labels, metrics, baselines, train/validation split strategy, and failure modes.
- Include model-card fields and monitoring alerts.""",
    "coding-question": """Domain-specific requirements for coding answers:
- Use the requested language.
- Include complete runnable code, edge cases, complexity, and focused tests.
- Avoid wrapping a simple algorithm answer in an AI-agent architecture unless the user asks for an agent.""",
    "general": """Specificity requirements:
- Convert vague statements into concrete steps, named components, expected inputs/outputs, and validation checks.
- If an agent or app can be inferred, provide a build-ready structure rather than a brainstorm.""",
}

AGENT_CREATOR_MODES = {"blueprint", "workflow", "prompts", "code", "review"}


def _normalize_mode(mode: str) -> str:
    aliases = {
        "architecture": "blueprint",
        "general": "blueprint",
    }
    return aliases.get(mode or "auto", mode or "auto")


def _template_for_mode(mode: str, task_type: str) -> str:
    if mode == "workflow":
        return "langgraph-workflow"
    if mode == "prompts":
        return "prompt-pack"
    if mode == "code":
        return "starter-code"
    if mode == "review":
        return "design-review"
    if mode == "blueprint":
        return task_type if task_type in TASK_TEMPLATES and task_type != "coding-question" else "agent-blueprint"
    return task_type if task_type in TASK_TEMPLATES else "agent-blueprint"


def _normalize_language(language: str) -> str:
    clean = (language or "auto").strip().lower()
    aliases = {
        "js": "javascript",
        "ts": "typescript",
        "py": "python",
        "c++": "cpp",
        "c#": "csharp",
        "html/css": "html-css",
        "html css": "html-css",
    }
    return aliases.get(clean, clean or "auto")


def _infer_language_from_task(task: str) -> str:
    text = task.lower()
    language_markers = (
        ("javascript", ("javascript", " js ", "node.js", "nodejs", "react")),
        ("typescript", ("typescript", " ts ")),
        ("java", (" java ", "spring boot")),
        ("cpp", ("c++", " cpp ")),
        ("c", (" c language", " in c ")),
        ("csharp", ("c#", ".net", "dotnet")),
        ("sql", ("sql", "mysql", "postgres", "database query")),
        ("html-css", ("html", "css", "tailwind")),
        ("go", ("golang", " go ")),
        ("rust", ("rust",)),
        ("php", ("php", "laravel")),
        ("ruby", ("ruby", "rails")),
        ("kotlin", ("kotlin",)),
        ("swift", ("swift",)),
        ("python", ("python", "pytest", "pandas", "fastapi", "django", "flask")),
    )
    padded = f" {text} "
    for language, markers in language_markers:
        if any(marker in padded for marker in markers):
            return language
    return "auto"


def _looks_like_solution_design_task(task: str) -> bool:
    text = task.lower()
    action_terms = (
        "create", "build", "develop", "design", "make", "architecture",
        "problem statement", "ai agent", "agent", "system", "app", "platform",
        "tool", "workflow",
    )
    output_terms = (
        "summary", "analysis", "comparison", "implementation", "suggestions",
        "methodology", "pipeline", "modules", "tech stack", "architecture",
        "recommend", "recommending", "resume", "dsa", "mock interview",
        "tracking progress", "progress tracking",
    )
    return any(term in text for term in action_terms) and any(term in text for term in output_terms)


def _classify_task_type(task: str, language: str = "auto") -> str:
    text = task.lower()
    if any(term in text for term in ("placement", "placements", "resume", "dsa", "mock interview", "interview questions", "progress tracking")):
        if any(term in text for term in ("student", "students", "prepare", "preparation", "job", "career")):
            return "placement-prep"
    if "research paper" in text or ("paper" in text and any(term in text for term in ("summary", "methodology", "comparison"))):
        return "research-analysis"
    if "ai agent" in text or "agent" in text:
        return "ai-agent"
    if any(term in text for term in ("web app", "website", "dashboard", "frontend", "backend", "api")):
        return "web-app"
    if any(term in text for term in ("machine learning", "ml project", "model training", "dataset", "prediction model")):
        return "ml-project"
    if language != "auto" or any(term in text for term in ("function", "code", "program", "algorithm", "query")):
        return "coding-question"
    return "general"


def _looks_like_python_coding_task(task: str, language: str = "auto") -> bool:
    text = task.lower()
    inferred_language = _infer_language_from_task(task)

    if _looks_like_solution_design_task(task):
        return False

    explanation_terms = (
        "explain", "describe", "what is", "how does", "why", "summarize",
        "draft", "write an email", "make notes", "plan",
    )
    if any(term in text for term in explanation_terms):
        return False

    if inferred_language in SUPPORTED_GENERAL_LANGUAGES:
        return False

    if language not in ("auto", "python"):
        return False

    if language == "auto" and inferred_language not in ("auto", "python"):
        return False

    coding_terms = (
        "python", "function", "class", "pytest", "algorithm", "leetcode",
        "write code", "implement", "return", "list[", "def ", "debug code",
        "binary search", "sort", "array", "string", "dictionary",
    )
    return any(term in text for term in coding_terms)


def _quality_review_answer(task: str, answer: str, language: str, task_type: str) -> str:
    llm = get_llm()
    domain_guide = DOMAIN_SPECIFICITY_GUIDES.get(task_type, DOMAIN_SPECIFICITY_GUIDES["general"])
    response = llm.invoke([
        SystemMessage(content=QUALITY_REVIEW_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Task type: {task_type}\n"
                f"Preferred language/output: {language}\n\n"
                f"{domain_guide}\n\n"
                f"Original task:\n{task}\n\n"
                f"Draft answer:\n{answer}"
            )
        ),
    ])
    return response.content.strip()


def run_general_agent(
    task: str,
    language: str = "auto",
    force_architecture: bool = False,
    artifact_mode: str = "blueprint",
) -> tuple[str, Optional[str], str]:
    llm = get_llm()
    inferred_language = _infer_language_from_task(task)
    effective_language = inferred_language if language == "auto" and inferred_language != "auto" else language
    task_type = _classify_task_type(task, effective_language)
    artifact_mode = _normalize_mode(artifact_mode)
    is_architecture = force_architecture or artifact_mode in AGENT_CREATOR_MODES or _looks_like_solution_design_task(task) or task_type in {
        "ai-agent", "research-analysis", "web-app", "ml-project"
    }
    template_key = _template_for_mode(artifact_mode, task_type)
    template = TASK_TEMPLATES.get(template_key, TASK_TEMPLATES["agent-blueprint"])
    domain_guide = DOMAIN_SPECIFICITY_GUIDES.get(task_type, DOMAIN_SPECIFICITY_GUIDES["general"])
    language_instruction = (
        "No preferred programming or output language was selected."
        if effective_language == "auto"
        else f"The user's preferred language or output format is: {effective_language}."
    )
    response = llm.invoke([
        SystemMessage(content=GENERAL_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Task type: {task_type}\n"
                f"Artifact mode: {artifact_mode}\n"
                f"Architecture mode: {is_architecture}\n"
                f"{language_instruction}\n\n"
                f"{template}\n\n"
                f"{domain_guide}\n\n"
                f"Task:\n{task}"
            )
        ),
    ])
    draft = response.content.strip()
    reviewed = _quality_review_answer(task, draft, effective_language, task_type)
    return reviewed, "Second-pass quality review completed.", task_type


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _run_request(req: RunRequest, progress=None) -> RunResponse:
    def emit(message: str, stage: str = "progress"):
        if progress:
            progress(message, stage)

    t0 = time.perf_counter()
    language = _normalize_language(req.language)
    inferred_language = _infer_language_from_task(req.task)
    if language == "auto" and inferred_language != "auto":
        language = inferred_language

    mode = _normalize_mode(req.mode)
    if mode == "auto":
        if _looks_like_python_coding_task(req.task, language):
            mode = "python"
        elif _classify_task_type(req.task, language) == "coding-question":
            mode = "code"
        else:
            mode = "blueprint"

    if mode == "python" and language not in ("auto", "python"):
        mode = "code"

    if mode in AGENT_CREATOR_MODES:
        emit("Preparing prompt template.", "template")
        try:
            emit("Calling primary model.", "model")
            answer, quality_review, task_type = run_general_agent(
                req.task,
                language,
                force_architecture=True,
                artifact_mode=mode,
            )
            emit("Quality review completed.", "review")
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
                task_type=_classify_task_type(req.task, language),
                quality_review=None,
            )

        elapsed = round(time.perf_counter() - t0, 2)
        return RunResponse(
            success=True,
            final_code=None,
            answer=answer,
            plan=f"{mode.title()} mode selected. Task type: {task_type}. A second-pass quality review was applied.",
            test_code=None,
            test_result=None,
            retry_count=0,
            error_message=None,
            elapsed_seconds=elapsed,
            mode=mode,
            language=language,
            task_type=task_type,
            quality_review=quality_review,
        )

    emit("Starting Python agent graph.", "pipeline")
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

    emit("Python graph finished.", "pipeline")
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
        task_type="coding-question",
        quality_review=None,
    )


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
    return {"status": "ok", "service": "agentforge-studio"}


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest):
    """
    Submit a coding task to the multi-agent pipeline.
    Blocks until the agent loop completes (or hits max_retries).
    """
    return _run_request(req)


@app.post("/run-stream")
def run_stream(req: RunRequest):
    def event_stream():
        yield _sse("progress", {"stage": "queued", "message": "Request received by backend."})
        queue: Queue[str] = Queue()
        result_holder: dict[str, RunResponse | Exception] = {}

        def progress(message: str, stage: str = "progress"):
            queue.put(_sse("progress", {"stage": stage, "message": message}))

        def worker():
            try:
                result_holder["result"] = _run_request(req, progress=progress)
            except Exception as exc:
                result_holder["error"] = exc

        thread = Thread(target=worker, daemon=True)
        thread.start()

        while thread.is_alive() or not queue.empty():
            try:
                yield queue.get(timeout=0.25)
            except Empty:
                continue

        if "error" in result_holder:
            yield _sse("error", {"message": str(result_holder["error"])})
            return

        result = result_holder["result"]
        yield _sse("result", result.model_dump())

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Dev server ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
    )
