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
import re
import sqlite3
import time
import uuid
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any, Literal, Optional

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

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DB_PATH = DATA_DIR / "agentforge.db"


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


class AgentCreateRequest(BaseModel):
    task: str = Field(..., min_length=3, description="Natural-language agent requirement")
    name: Optional[str] = Field(default=None, description="Optional display name")
    language: str = Field(default="auto", description="Preferred implementation/output language")


class AgentRunRequest(BaseModel):
    input: str = Field(..., min_length=1, description="User message/input for the saved agent")


class AgentSummary(BaseModel):
    id: str
    name: str
    description: str
    task_type: str
    created_at: str
    updated_at: str


class AgentDetail(AgentSummary):
    spec: dict[str, Any]
    memory: dict[str, Any] = {}
    recent_runs: list[dict[str, Any]] = []


class AgentCreateResponse(BaseModel):
    agent: AgentDetail
    artifact: str


class AgentRunResponse(BaseModel):
    agent_id: str
    output: str
    memory: dict[str, Any]
    run_id: str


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
    "financial-advisor": """Use this financial-advisor agent response template:
1. Problem Understanding and Advice Boundary
2. User Inputs and Generated Outputs
3. Spending Analysis Workflow
4. Budget Recommendation Logic
5. Savings Strategy Logic
6. Investment Suitability and Risk Profiling
7. Agent Modules / LangGraph Nodes
8. Data Models and API Endpoints
9. Compliance, Privacy, and Safety Guardrails
10. Evaluation Metrics
11. Implementation Plan
12. Future Upgrades""",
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
    "financial-advisor": """Domain-specific requirements for a personal-finance advisor agent:
- Include transaction_ingestor, merchant_categorizer, cashflow_analyzer, budget_gap_detector, savings_goal_planner, risk_profile_assessor, investment_allocator, advice_safety_reviewer, and financial_plan_presenter nodes.
- Define schemas for user_profile, transaction, category_summary, budget_rule, savings_goal, risk_profile, investment_recommendation, disclosure, and action_plan.
- Include budget logic for needs/wants/savings ratios, recurring bills, subscription detection, emergency-fund target, debt prioritization, and monthly surplus/deficit.
- Include investment logic for horizon, liquidity need, risk tolerance, diversification, asset allocation bands, and prohibited personalized claims such as guaranteed returns.
- Include API endpoints for transaction upload, category review, budget plan, risk questionnaire, investment strategy, and plan export.
- Include compliance guardrails: educational output, no guarantee language, high-risk warning, human-advisor escalation, consent for financial data, and data encryption.""",
    "coding-question": """Domain-specific requirements for coding answers:
- Use the requested language.
- Include complete runnable code, edge cases, complexity, and focused tests.
- Avoid wrapping a simple algorithm answer in an AI-agent architecture unless the user asks for an agent.""",
    "general": """Specificity requirements:
- Convert vague statements into concrete steps, named components, expected inputs/outputs, and validation checks.
- If an agent or app can be inferred, provide a build-ready structure rather than a brainstorm.""",
}

DOMAIN_ADAPTATION_PROTOCOL = """Universal Domain Adaptation Protocol:
Before producing the final artifact, infer domain details from the user's problem statement instead of relying on a hardcoded template.
1. Extract domain objects: the real entities, documents, users, records, events, and outputs mentioned or implied by the prompt.
2. Extract domain actions: the lifecycle verbs the system must perform, such as ingest, parse, validate, score, rank, recommend, compare, monitor, notify, or export.
3. Convert those actions into node names using domain language, for example {artifact}_ingestor, {entity}_validator, {goal}_planner, {risk}_reviewer, and {output}_presenter.
4. Build schemas from the extracted objects, with concrete field names, validation rules, and examples.
5. Define tools from the required evidence sources, APIs, files, databases, models, calculators, or user inputs.
6. Add domain safety controls based on risk level: privacy, consent, compliance, confidence thresholds, harmful-output checks, and human escalation.
7. Add evaluation metrics that match the domain outcome, not generic model quality only.
8. Include one sample run using the user's exact scenario.

Do not say a domain needs a custom template. Generate a specific workflow by applying this protocol."""

AGENT_SPEC_SYSTEM_PROMPT = """You create safe executable AI agent specifications for AgentForge Studio.
Return only valid JSON. Do not wrap the JSON in Markdown.

The JSON must match this shape:
{
  "name": "short agent name",
  "description": "one sentence",
  "task_type": "domain or category",
  "input_schema": {"field_name": {"type": "string", "description": "why it is needed", "required": true}},
  "output_schema": {"field_name": {"type": "string", "description": "what it returns"}},
  "nodes": [
    {
      "name": "domain_specific_node_name",
      "purpose": "what this node does",
      "reads": ["state_key"],
      "writes": ["state_key"],
      "prompt": "node-specific instruction"
    }
  ],
  "memory_keys": ["important_state_to_remember"],
  "safety_rules": ["privacy, compliance, confidence, or escalation rule"],
  "evaluation_metrics": ["domain-specific metric"],
  "run_instructions": "how the runtime should use this agent"
}

Rules:
- Use the Universal Domain Adaptation Protocol.
- Create 4 to 8 domain-specific nodes.
- Use concrete field names, not placeholders.
- The spec must be executable by a generic runtime using LLM prompts and stored memory.
- Do not include Python code."""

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
    if any(term in text for term in ("financial advisor", "finance", "budget", "budgeting", "investment", "spending pattern", "saving strategy", "savings strategy")):
        return "financial-advisor"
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


def _domain_context(task_type: str) -> str:
    specific_guide = DOMAIN_SPECIFICITY_GUIDES.get(task_type, DOMAIN_SPECIFICITY_GUIDES["general"])
    return f"{DOMAIN_ADAPTATION_PROTOCOL}\n\nOptional task-type booster:\n{specific_guide}"


def _build_agent_prompt_context(
    task: str,
    task_type: str,
    artifact_mode: str,
    is_architecture: bool,
    template: str,
    language_instruction: str,
) -> str:
    return (
        f"Task type: {task_type}\n"
        f"Artifact mode: {artifact_mode}\n"
        f"Architecture mode: {is_architecture}\n"
        f"{language_instruction}\n\n"
        f"{template}\n\n"
        f"{_domain_context(task_type)}\n\n"
        f"Task:\n{task}"
    )


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "agent"


def _connect_db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _connect_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agents (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                task_type TEXT NOT NULL,
                spec_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_runs (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                user_input TEXT NOT NULL,
                output TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(agent_id) REFERENCES agents(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_memory (
                agent_id TEXT NOT NULL,
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(agent_id, memory_key),
                FOREIGN KEY(agent_id) REFERENCES agents(id)
            )
            """
        )


def _load_agent_memory(agent_id: str) -> dict[str, Any]:
    _init_db()
    with _connect_db() as conn:
        rows = conn.execute(
            "SELECT memory_key, memory_value FROM agent_memory WHERE agent_id = ? ORDER BY memory_key",
            (agent_id,),
        ).fetchall()
    memory: dict[str, Any] = {}
    for row in rows:
        try:
            memory[row["memory_key"]] = json.loads(row["memory_value"])
        except json.JSONDecodeError:
            memory[row["memory_key"]] = row["memory_value"]
    return memory


def _load_recent_runs(agent_id: str, limit: int = 5) -> list[dict[str, Any]]:
    _init_db()
    with _connect_db() as conn:
        rows = conn.execute(
            """
            SELECT id, user_input, output, created_at
            FROM agent_runs
            WHERE agent_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (agent_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def _row_to_agent_detail(row: sqlite3.Row) -> AgentDetail:
    spec = json.loads(row["spec_json"])
    return AgentDetail(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        task_type=row["task_type"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        spec=spec,
        memory=_load_agent_memory(row["id"]),
        recent_runs=_load_recent_runs(row["id"]),
    )


def _load_agent(agent_id: str) -> AgentDetail:
    _init_db()
    with _connect_db() as conn:
        row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Agent not found.")
    return _row_to_agent_detail(row)


def _extract_json_object(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model did not return a JSON object.")
        return json.loads(text[start : end + 1])


def _fallback_agent_spec(task: str, task_type: str, name: Optional[str] = None) -> dict[str, Any]:
    base_name = name or f"{task_type.replace('-', ' ').title()} Agent"
    return {
        "name": base_name,
        "description": task[:180],
        "task_type": task_type,
        "input_schema": {
            "user_request": {
                "type": "string",
                "description": "The user's current request for this agent.",
                "required": True,
            }
        },
        "output_schema": {
            "response": {
                "type": "markdown",
                "description": "A structured, domain-specific response.",
            }
        },
        "nodes": [
            {
                "name": "request_intake",
                "purpose": "Understand the user's request and required output.",
                "reads": ["user_request"],
                "writes": ["normalized_request"],
                "prompt": "Extract the user's goal, constraints, missing information, and expected output.",
            },
            {
                "name": "domain_planner",
                "purpose": "Create a domain-specific plan using the stored agent specification.",
                "reads": ["normalized_request", "memory"],
                "writes": ["plan"],
                "prompt": "Build a concrete plan using domain objects, actions, constraints, and prior memory.",
            },
            {
                "name": "response_generator",
                "purpose": "Generate the final answer.",
                "reads": ["plan"],
                "writes": ["response"],
                "prompt": "Return a practical, structured answer with next actions and safety notes.",
            },
        ],
        "memory_keys": ["user_preferences", "important_facts", "previous_outputs"],
        "safety_rules": ["Do not invent unsupported facts.", "Ask for missing high-impact information."],
        "evaluation_metrics": ["specificity", "actionability", "correctness", "safety"],
        "run_instructions": "Use the nodes in order and update memory after each successful run.",
    }


def _validate_agent_spec(spec: dict[str, Any], task: str, task_type: str, name: Optional[str]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        spec = {}
    fallback = _fallback_agent_spec(task, task_type, name)
    merged = {**fallback, **spec}
    merged["name"] = name or str(merged.get("name") or fallback["name"])[:80]
    merged["description"] = str(merged.get("description") or fallback["description"])[:240]
    merged["task_type"] = str(merged.get("task_type") or task_type)
    for key in ("input_schema", "output_schema"):
        if not isinstance(merged.get(key), dict) or not merged[key]:
            merged[key] = fallback[key]
    for key in ("nodes", "memory_keys", "safety_rules", "evaluation_metrics"):
        if not isinstance(merged.get(key), list) or not merged[key]:
            merged[key] = fallback[key]
    return merged


def create_agent_spec(task: str, language: str = "auto", name: Optional[str] = None) -> dict[str, Any]:
    llm = get_llm()
    normalized_language = _normalize_language(language)
    inferred_language = _infer_language_from_task(task)
    effective_language = inferred_language if normalized_language == "auto" and inferred_language != "auto" else normalized_language
    task_type = _classify_task_type(task, effective_language)
    language_instruction = (
        "No preferred programming or output language was selected."
        if effective_language == "auto"
        else f"Preferred output language/stack: {effective_language}."
    )
    response = llm.invoke([
        SystemMessage(content=AGENT_SPEC_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Task type: {task_type}\n"
                f"Requested name: {name or '(choose one)'}\n"
                f"{language_instruction}\n\n"
                f"{_domain_context(task_type)}\n\n"
                f"Problem statement:\n{task}"
            )
        ),
    ])
    try:
        spec = _extract_json_object(response.content.strip())
    except Exception:
        spec = _fallback_agent_spec(task, task_type, name)
    return _validate_agent_spec(spec, task, task_type, name)


def _save_agent_spec(spec: dict[str, Any]) -> AgentDetail:
    _init_db()
    now = _utc_now()
    agent_id = f"{_slugify(spec['name'])}-{uuid.uuid4().hex[:8]}"
    with _connect_db() as conn:
        conn.execute(
            """
            INSERT INTO agents (id, name, description, task_type, spec_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_id,
                spec["name"],
                spec["description"],
                spec["task_type"],
                json.dumps(spec, ensure_ascii=False),
                now,
                now,
            ),
        )
    return _load_agent(agent_id)


def _run_saved_agent(agent: AgentDetail, user_input: str) -> str:
    llm = get_llm()
    spec = agent.spec
    memory = agent.memory
    recent_runs = agent.recent_runs[:3]
    response = llm.invoke([
        SystemMessage(
            content=(
                f"You are the saved AgentForge agent named {agent.name}.\n"
                f"Description: {agent.description}\n"
                "Use the stored JSON spec as your runtime contract. Follow its nodes, memory keys, "
                "safety rules, and evaluation metrics. Return a useful answer directly to the user."
            )
        ),
        HumanMessage(
            content=(
                f"Agent spec JSON:\n{json.dumps(spec, indent=2)}\n\n"
                f"Stored memory:\n{json.dumps(memory, indent=2)}\n\n"
                f"Recent runs:\n{json.dumps(recent_runs, indent=2)}\n\n"
                f"User input:\n{user_input}"
            )
        ),
    ])
    return response.content.strip()


def _store_agent_run(agent_id: str, user_input: str, output: str) -> str:
    _init_db()
    run_id = uuid.uuid4().hex
    now = _utc_now()
    with _connect_db() as conn:
        conn.execute(
            """
            INSERT INTO agent_runs (id, agent_id, user_input, output, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, agent_id, user_input, output, now),
        )
        conn.execute(
            """
            INSERT INTO agent_memory (agent_id, memory_key, memory_value, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(agent_id, memory_key) DO UPDATE SET
                memory_value = excluded.memory_value,
                updated_at = excluded.updated_at
            """,
            (
                agent_id,
                "last_interaction",
                json.dumps({"input": user_input, "output": output[:2000], "at": now}, ensure_ascii=False),
                now,
            ),
        )
    return run_id


def _quality_review_answer(task: str, answer: str, language: str, task_type: str) -> str:
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content=QUALITY_REVIEW_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Task type: {task_type}\n"
                f"Preferred language/output: {language}\n\n"
                f"{_domain_context(task_type)}\n\n"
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
    language_instruction = (
        "No preferred programming or output language was selected."
        if effective_language == "auto"
        else f"The user's preferred language or output format is: {effective_language}."
    )
    response = llm.invoke([
        SystemMessage(content=GENERAL_SYSTEM_PROMPT),
        HumanMessage(
            content=_build_agent_prompt_context(
                task=task,
                task_type=task_type,
                artifact_mode=artifact_mode,
                is_architecture=is_architecture,
                template=template,
                language_instruction=language_instruction,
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


@app.get("/agents", response_model=list[AgentSummary])
def list_agents():
    _init_db()
    with _connect_db() as conn:
        rows = conn.execute(
            """
            SELECT id, name, description, task_type, created_at, updated_at
            FROM agents
            ORDER BY updated_at DESC
            """
        ).fetchall()
    return [AgentSummary(**dict(row)) for row in rows]


@app.post("/agents", response_model=AgentCreateResponse)
def create_agent(req: AgentCreateRequest):
    spec = create_agent_spec(req.task, language=req.language, name=req.name)
    agent = _save_agent_spec(spec)
    artifact = (
        f"# {agent.name}\n\n"
        f"{agent.description}\n\n"
        f"## Saved Agent ID\n{agent.id}\n\n"
        f"## Nodes\n"
        + "\n".join(f"- `{node.get('name', 'node')}`: {node.get('purpose', '')}" for node in agent.spec.get("nodes", []))
        + "\n\n## Memory Keys\n"
        + "\n".join(f"- `{key}`" for key in agent.spec.get("memory_keys", []))
    )
    return AgentCreateResponse(agent=agent, artifact=artifact)


@app.get("/agents/{agent_id}", response_model=AgentDetail)
def get_agent(agent_id: str):
    return _load_agent(agent_id)


@app.post("/agents/{agent_id}/run", response_model=AgentRunResponse)
def run_saved_agent(agent_id: str, req: AgentRunRequest):
    agent = _load_agent(agent_id)
    output = _run_saved_agent(agent, req.input)
    run_id = _store_agent_run(agent_id, req.input, output)
    memory = _load_agent_memory(agent_id)
    return AgentRunResponse(agent_id=agent_id, output=output, memory=memory, run_id=run_id)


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
