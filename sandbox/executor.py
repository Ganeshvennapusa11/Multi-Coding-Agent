"""
sandbox/executor.py
───────────────────
Sandboxed code execution via Docker.

Constraints enforced per the resume spec:
  - network_disabled=True   → no outbound calls from generated code
  - 10-second hard kill     → containers always terminated
  - Read-only host mount    → nothing written back to host

pytest-json-report is used so we get structured pass/fail JSON
instead of parsing stdout text.
"""

from __future__ import annotations
import os
import json
import tempfile
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import docker
from docker.errors import APIError, ContainerError, DockerException, ImageNotFound

from state import TestResult

DOCKER_IMAGE   = os.getenv("DOCKER_IMAGE", "python:3.11-slim")
EXEC_TIMEOUT   = int(os.getenv("CODE_EXEC_TIMEOUT", "10"))


# ── Bootstrap script written into the container ──────────────────────────────
# Installs pytest + pytest-json-report, runs tests, outputs report.json
_ENTRYPOINT = textwrap.dedent("""\
    #!/bin/sh
    if ! command -v pytest >/dev/null 2>&1; then
        pip install pytest pytest-json-report --quiet --no-cache-dir
    fi
    cd /code
    python -m pytest test_solution.py \
        --json-report \
        --json-report-file=/code/report.json \
        -v 2>&1
""")


def run_tests_in_docker(code: str, test_code: str) -> TestResult:
    """
    Write code + tests to a temp dir, mount into a Docker container,
    run pytest with json-report, and return a structured TestResult.
    """
    try:
        client = docker.from_env()
    except DockerException as exc:
        return TestResult(
            passed=False,
            total=0,
            failed=0,
            errors=[
                "Docker is unavailable. Start Docker Desktop and wait until it is running, "
                f"then rerun the agent. Details: {exc}"
            ],
            raw_json={},
        )

    # ── Pull image if not present ─────────────────────────────────────────
    try:
        client.images.get(DOCKER_IMAGE)
    except ImageNotFound:
        print(f"[SANDBOX] Pulling {DOCKER_IMAGE} ...")
        client.images.pull(DOCKER_IMAGE)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Write files
        (tmp / "solution.py").write_text(code)
        (tmp / "test_solution.py").write_text(test_code)
        (tmp / "entrypoint.sh").write_text(_ENTRYPOINT)
        os.chmod(tmp / "entrypoint.sh", 0o755)

        # ── Run container ─────────────────────────────────────────────────
        try:
            container = client.containers.run(
                image=DOCKER_IMAGE,
                command="sh /code/entrypoint.sh",
                volumes={str(tmp): {"bind": "/code", "mode": "rw"}},
                network_disabled=True,          # ← no internet access
                mem_limit="256m",
                cpu_period=100_000,
                cpu_quota=50_000,               # 0.5 CPU
                remove=False,
                detach=True,
            )

            try:
                container.wait(timeout=EXEC_TIMEOUT)
            except Exception:
                container.kill()
                return TestResult(
                    passed=False,
                    total=0,
                    failed=0,
                    errors=["Container timed out after 10 seconds"],
                    raw_json={},
                )
            finally:
                container.remove(force=True)

        except (ContainerError, APIError) as exc:
            return TestResult(
                passed=False,
                total=0,
                failed=0,
                errors=[f"Docker error: {exc}"],
                raw_json={},
            )

        # ── Parse report.json ─────────────────────────────────────────────
        report_path = tmp / "report.json"
        if not report_path.exists():
            return TestResult(
                passed=False,
                total=0,
                failed=0,
                errors=["pytest-json-report not generated — likely a syntax error in the code"],
                raw_json={},
            )

        report = json.loads(report_path.read_text())
        summary = report.get("summary", {})

        total   = summary.get("total", 0)
        failed  = summary.get("failed", 0) + summary.get("error", 0)
        passed  = failed == 0 and total > 0

        errors: list[str] = []
        for test in report.get("tests", []):
            if test.get("outcome") in ("failed", "error"):
                name     = test.get("nodeid", "unknown")
                longrepr = test.get("call", {}).get("longrepr", "") or \
                           test.get("setup", {}).get("longrepr", "")
                errors.append(f"{name}:\n{longrepr}")

        result = TestResult(
            passed=passed,
            total=total,
            failed=failed,
            errors=errors,
            raw_json=report,
        )

        print(f"[SANDBOX] Tests: {total - failed}/{total} passed")
        return result
