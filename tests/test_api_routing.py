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


def test_financial_advisor_problem_uses_dedicated_template():
    task = (
        "Many individuals struggle with budgeting and investment planning. "
        "Develop an AI financial advisor that analyzes spending patterns and "
        "suggests saving and investment strategies."
    )

    assert server._classify_task_type(task) == "financial-advisor"
    assert server._template_for_mode("blueprint", "financial-advisor") == "financial-advisor"

    guide = server.DOMAIN_SPECIFICITY_GUIDES["financial-advisor"]
    assert "transaction_ingestor" in guide
    assert "budget_gap_detector" in guide
    assert "investment_allocator" in guide
    assert "no guarantee language" in guide


def test_financial_agent_wording_does_not_fall_back_to_generic_agent():
    task = "Create an AI agent for finance that reviews budgets and investment goals."

    assert server._classify_task_type(task) == "financial-advisor"


def test_unknown_domain_still_gets_universal_domain_adaptation_context():
    task = (
        "Develop an AI logistics agent that predicts shipment delays, recommends route changes, "
        "and alerts warehouse managers."
    )
    task_type = server._classify_task_type(task)
    context = server._build_agent_prompt_context(
        task=task,
        task_type=task_type,
        artifact_mode="blueprint",
        is_architecture=True,
        template=server.TASK_TEMPLATES["agent-blueprint"],
        language_instruction="No preferred programming or output language was selected.",
    )

    assert task_type == "ai-agent"
    assert "Universal Domain Adaptation Protocol" in context
    assert "Extract domain objects" in context
    assert "Convert those actions into node names" in context
    assert "sample run using the user's exact scenario" in context
    assert "logistics agent" in context


def test_review_context_also_uses_universal_domain_adaptation():
    context = server._domain_context("general")

    assert "Universal Domain Adaptation Protocol" in context
    assert "Optional task-type booster" in context
    assert "Do not say a domain needs a custom template" in context


def test_agent_spec_fallback_is_executable_shape():
    spec = server._fallback_agent_spec(
        "Create an AI logistics agent that predicts shipment delays.",
        "ai-agent",
        "Logistics Delay Agent",
    )

    assert spec["name"] == "Logistics Delay Agent"
    assert spec["input_schema"]["user_request"]["required"] is True
    assert len(spec["nodes"]) >= 3
    assert "memory_keys" in spec


def test_saved_agent_create_list_get_and_run(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server, "DB_PATH", tmp_path / "agentforge-test.db")
    monkeypatch.setattr(
        server,
        "create_agent_spec",
        lambda task, language="auto", name=None: {
            "name": name or "Logistics Delay Agent",
            "description": "Predicts shipment delays and recommends route changes.",
            "task_type": "ai-agent",
            "input_schema": {"shipment_status": {"type": "string", "required": True}},
            "output_schema": {"recommendation": {"type": "markdown"}},
            "nodes": [
                {
                    "name": "shipment_ingestor",
                    "purpose": "Read shipment status.",
                    "reads": ["shipment_status"],
                    "writes": ["normalized_status"],
                    "prompt": "Normalize shipment data.",
                }
            ],
            "memory_keys": ["last_interaction"],
            "safety_rules": ["Do not invent tracking events."],
            "evaluation_metrics": ["delay_prediction_specificity"],
            "run_instructions": "Use stored shipment context.",
        },
    )
    monkeypatch.setattr(
        server,
        "_run_saved_agent",
        lambda agent, user_input: f"{agent.name} handled: {user_input}",
    )
    client = TestClient(server.app)

    created = client.post(
        "/agents",
        json={"task": "Create a logistics delay agent", "name": "Logistics Delay Agent"},
    )
    assert created.status_code == 200
    agent = created.json()["agent"]
    assert agent["name"] == "Logistics Delay Agent"

    listed = client.get("/agents")
    assert listed.status_code == 200
    assert listed.json()[0]["id"] == agent["id"]

    detail = client.get(f"/agents/{agent['id']}")
    assert detail.status_code == 200
    assert detail.json()["spec"]["nodes"][0]["name"] == "shipment_ingestor"

    run = client.post(
        f"/agents/{agent['id']}/run",
        json={"input": "Shipment A is delayed by 2 hours"},
    )
    body = run.json()
    assert run.status_code == 200
    assert "handled" in body["output"]
    assert "last_interaction" in body["memory"]
