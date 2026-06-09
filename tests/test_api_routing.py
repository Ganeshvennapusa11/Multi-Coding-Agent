from fastapi.testclient import TestClient

import api.server as server


def test_research_agent_problem_statement_uses_general_solution_design():
    task = (
        "Researchers spend hours reading papers and extracting useful information. "
        "Create an AI agent that reads research papers and automatically generates "
        "summaries, methodology analysis, comparison tables, and implementation suggestions."
    )

    assert server._looks_like_solution_design_task(task) is True
    assert server._looks_like_python_coding_task(task, "auto") is False


def test_javascript_coding_question_does_not_enter_python_pipeline():
    task = "Write a JavaScript function to debounce an input handler"

    assert server._infer_language_from_task(task) == "javascript"
    assert server._looks_like_python_coding_task(task, "auto") is False


def test_auto_mode_routes_non_python_language_to_code_artifact(monkeypatch):
    monkeypatch.setattr(
        server,
        "run_general_agent",
        lambda task, language="auto", force_architecture=False, artifact_mode="blueprint": (
            f"{language}: implementation-ready answer",
            "reviewed",
            "coding-question",
        ),
    )
    client = TestClient(server.app)

    response = client.post(
        "/run",
        json={
            "task": "Write a JavaScript function to debounce an input handler",
            "mode": "auto",
            "language": "auto",
            "max_retries": 0,
        },
    )

    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == "code"
    assert body["language"] == "javascript"
    assert body["answer"] == "javascript: implementation-ready answer"
    assert body["quality_review"] == "reviewed"


def test_auto_mode_routes_solution_design_to_blueprint(monkeypatch):
    monkeypatch.setattr(
        server,
        "run_general_agent",
        lambda task, language="auto", force_architecture=False, artifact_mode="blueprint": (
            "blueprint answer",
            "reviewed",
            "research-analysis",
        ),
    )
    client = TestClient(server.app)

    response = client.post(
        "/run",
        json={
            "task": "Create an AI agent for research paper summaries, methodology analysis, comparison tables, and implementation suggestions.",
            "mode": "auto",
            "language": "auto",
            "max_retries": 0,
        },
    )

    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == "blueprint"
    assert body["task_type"] == "research-analysis"
    assert body["answer"] == "blueprint answer"


def test_run_stream_returns_progress_and_result(monkeypatch):
    monkeypatch.setattr(
        server,
        "run_general_agent",
        lambda task, language="auto", force_architecture=False, artifact_mode="blueprint": (
            "streamed answer",
            "reviewed",
            "general",
        ),
    )
    client = TestClient(server.app)

    with client.stream(
        "POST",
        "/run-stream",
        json={
            "task": "Explain binary search simply",
            "mode": "blueprint",
            "language": "auto",
            "max_retries": 0,
        },
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert "event: progress" in body
    assert "event: result" in body
    assert "streamed answer" in body


def test_placement_prep_problem_uses_dedicated_template(monkeypatch):
    task = (
        "Design an AI agent that helps students prepare for placements by analyzing resumes, "
        "recommending DSA topics, generating mock interview questions, and tracking progress."
    )

    assert server._classify_task_type(task) == "placement-prep"
    assert server._looks_like_solution_design_task(task) is True


def test_agent_creator_modes_are_supported(monkeypatch):
    seen_modes = []

    def fake_agent(task, language="auto", force_architecture=False, artifact_mode="blueprint"):
        seen_modes.append(artifact_mode)
        return f"{artifact_mode} artifact", "reviewed", "ai-agent"

    monkeypatch.setattr(server, "run_general_agent", fake_agent)
    client = TestClient(server.app)

    for mode in ["blueprint", "workflow", "prompts", "code", "review"]:
        response = client.post(
            "/run",
            json={
                "task": "Create a customer support AI agent",
                "mode": mode,
                "language": "auto",
                "max_retries": 0,
            },
        )
        body = response.json()
        assert response.status_code == 200
        assert body["mode"] == mode
        assert body["answer"] == f"{mode} artifact"

    assert seen_modes == ["blueprint", "workflow", "prompts", "code", "review"]


def test_code_mode_uses_fastapi_langgraph_starter_template():
    template_key = server._template_for_mode("code", "placement-prep")
    template = server.TASK_TEMPLATES[template_key]

    assert template_key == "starter-code"
    assert "FastAPI" in template
    assert "LangGraph StateGraph" in template
    assert "Use FastAPI, not Flask." in template


def test_placement_prep_specificity_guide_prevents_generic_workflows():
    guide = server.DOMAIN_SPECIFICITY_GUIDES["placement-prep"]

    assert "resume_parser" in guide
    assert "dsa_gap_analyzer" in guide
    assert "weekly_plan_builder" in guide
    assert "resume upload" in guide
    assert "scoring rubrics" in guide


def test_health_uses_agentforge_service_name():
    client = TestClient(server.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["service"] == "agentforge-studio"
