"""Unit tests for TerminalBenchAdapter: import, isolation, Docker commands, and host grading."""

from __future__ import annotations

from pathlib import Path

import pytest

from egg_bench.adapters.terminal_bench import (
    TerminalBenchAdapter,
    build_docker_agent_cmd,
    build_docker_build_cmd,
    build_docker_grade_cmd,
    build_docker_rm_cmd,
    build_docker_run_cmd,
)
from egg_bench.config import load_task
from egg_bench.models import AgentProfile, TaskSpec


def _create_mock_tb_task_dir(task_dir: Path, use_instruction_md: bool = False) -> Path:
    """Create a realistic mock Terminal-Bench 2.0 / Harbor task directory."""
    task_dir.mkdir(parents=True, exist_ok=True)
    tests_dir = task_dir / "tests"
    tests_dir.mkdir()

    if use_instruction_md:
        (task_dir / "instruction.md").write_text(
            "Create a file named `answer.txt` containing `42`.\n",
            encoding="utf-8",
        )
    else:
        (task_dir / "task.yaml").write_text(
            "instruction: |\n"
            "  Create a file named `answer.txt` in the working directory containing `42`.\n"
            "max_agent_timeout_sec: 1800\n"
            "category: systems\n"
            "difficulty: medium\n",
            encoding="utf-8",
        )

    (task_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "WORKDIR /app\n"
        "COPY starter.txt /app/starter.txt\n",
        encoding="utf-8",
    )
    (task_dir / "starter.txt").write_text("hello starter\n", encoding="utf-8")
    (task_dir / "solution.sh").write_text(
        "#!/usr/bin/env bash\n"
        "echo 42 > answer.txt\n",
        encoding="utf-8",
    )

    (tests_dir / "test_outputs.py").write_text(
        "from pathlib import Path\n\n"
        "def test_starter_exists() -> None:\n"
        "    assert Path('starter.txt').exists()\n\n"
        "def test_answer_file() -> None:\n"
        "    p = Path('answer.txt')\n"
        "    assert p.exists(), 'answer.txt missing'\n"
        "    assert p.read_text(encoding='utf-8').strip() == '42'\n",
        encoding="utf-8",
    )
    (tests_dir / "run-tests.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'pytest -q "${TEST_DIR:-tests}/test_outputs.py"\n',
        encoding="utf-8",
    )
    return task_dir


def _make_profile() -> AgentProfile:
    return AgentProfile(
        name="vanilla",
        description="Vanilla profile",
        model="test/model",
        thinking="high",
        no_extensions=True,
        no_mcp=True,
        env={"DEMO_ENV": "1"},
    )


def test_import_task_yaml_and_loadable(tmp_path: Path) -> None:
    tb_src = _create_mock_tb_task_dir(tmp_path / "make-answer-task")
    tasks_root = tmp_path / "tasks"

    yaml_path = TerminalBenchAdapter.import_task(tb_src, tasks_root)
    assert yaml_path == tasks_root / "terminal_bench" / "make-answer-task.yaml"
    assert yaml_path.exists()

    loaded = load_task(str(yaml_path))
    assert loaded.id == "terminal_bench/make-answer-task"
    assert loaded.suite == "terminal_bench"
    assert loaded.timeout_sec == 1800
    assert "answer.txt" in loaded.prompt
    assert loaded.raw["task_dir"] == str(tb_src.resolve())
    assert loaded.raw["dockerfile"] == "Dockerfile"
    assert loaded.raw["tests_subdir"] == "tests"
    assert loaded.raw["test_script"] == "run-tests.sh"
    assert loaded.raw["category"] == "systems"
    assert loaded.raw["difficulty"] == "medium"


def test_import_task_instruction_md_fallback(tmp_path: Path) -> None:
    tb_src = _create_mock_tb_task_dir(tmp_path / "harbor-md-task", use_instruction_md=True)
    out_yaml = tmp_path / "custom" / "harbor.yaml"

    written = TerminalBenchAdapter.import_task(
        tb_src,
        tmp_path / "tasks",
        task_id="terminal_bench/harbor-custom",
        out_path=out_yaml,
    )
    assert written == out_yaml
    loaded = load_task(str(written))
    assert loaded.id == "terminal_bench/harbor-custom"
    assert "42" in loaded.prompt


def test_prepare_requires_task_dir(tmp_path: Path) -> None:
    adapter = TerminalBenchAdapter()
    task = TaskSpec(
        id="terminal_bench/unconfigured",
        suite="terminal_bench",
        description="Missing task_dir",
        prompt="Do the task.",
        raw={"task_dir": ""},
    )
    with pytest.raises(ValueError, match="import-tb"):
        adapter.prepare(task, tmp_path / "run_missing", _make_profile())


def test_prepare_excludes_tests_and_solution_and_supports_host_pi(tmp_path: Path) -> None:
    tb_src = _create_mock_tb_task_dir(tmp_path / "secret-task")
    tasks_root = tmp_path / "tasks"
    yaml_path = TerminalBenchAdapter.import_task(tb_src, tasks_root)
    task = load_task(str(yaml_path))

    adapter = TerminalBenchAdapter()
    assert adapter.supports_host_pi(task) is False
    assert adapter.supports_host_pi() is False

    run_dir = tmp_path / "runs" / "run-001"
    prepared = adapter.prepare(task, run_dir, _make_profile())
    build_ctx = Path(prepared.metadata["build_ctx"])

    # Starter asset & Dockerfile are copied
    assert (build_ctx / "Dockerfile").exists()
    assert (build_ctx / "starter.txt").exists()

    # Hidden tests and oracle solution MUST NOT exist in build_ctx or workspace_dir
    assert not (build_ctx / "tests").exists()
    assert not (build_ctx / "solution.sh").exists()
    assert not (prepared.workspace_dir / "tests").exists()
    assert not (prepared.workspace_dir / "solution.sh").exists()

    # Hidden tests path is stored only in metadata for post-run grading
    assert Path(prepared.metadata["hidden_tests_dir"]) == (tb_src / "tests").resolve()
    assert prepared.metadata["image_tag"] == "egg-bench-tb-secret-task:run-001"

    # Dry-run execute_agent returns planned Docker commands cleanly without Docker daemon
    exec_res = adapter.execute_agent(task, prepared, _make_profile(), timeout_sec=300, dry_run=True)
    assert exec_res is not None
    assert exec_res["dry_run"] is True
    assert exec_res["exit_code"] == 0
    planned = exec_res["planned_commands"]
    assert planned["build"][:3] == ["docker", "build", "-t"]
    assert planned["run"][:3] == ["docker", "run", "-d"]
    assert planned["grade_cp"][:2] == ["docker", "cp"]
    assert planned["grade_exec"][:2] == ["docker", "exec"]
    assert "/tests/run-tests.sh" in planned["grade_exec"]


def test_docker_command_builders(tmp_path: Path) -> None:
    build_ctx = tmp_path / "ctx"
    session_dir = tmp_path / "sessions"
    hidden_tests = tmp_path / "hidden_tests"
    profile = _make_profile()

    build_cmd = build_docker_build_cmd(
        build_ctx=build_ctx,
        image_tag="egg-bench-tb-demo:r1",
        dockerfile="Dockerfile",
        build_args={"FOO": "bar"},
    )
    assert build_cmd == [
        "docker",
        "build",
        "-t",
        "egg-bench-tb-demo:r1",
        "-f",
        str(build_ctx / "Dockerfile"),
        "--build-arg",
        "FOO=bar",
        str(build_ctx),
    ]

    run_cmd = build_docker_run_cmd(
        image_tag="egg-bench-tb-demo:r1",
        container_name="egg-bench-tb-demo-r1",
        session_dir=session_dir,
        workdir="/app",
        extra_run_args=["--memory=4g"],
        env={"API_KEY": "xyz"},
    )
    assert run_cmd[:5] == ["docker", "run", "-d", "--name", "egg-bench-tb-demo-r1"]
    assert f"{session_dir.resolve()}:/egg-bench-sessions" in run_cmd
    assert "--memory=4g" in run_cmd
    assert "API_KEY=xyz" in run_cmd
    assert run_cmd[-3:] == ["egg-bench-tb-demo:r1", "sleep", "infinity"]

    agent_cmd = build_docker_agent_cmd(
        container_name="egg-bench-tb-demo-r1",
        profile=profile,
        prompt="Solve it",
    )
    assert agent_cmd[:6] == ["docker", "exec", "-w", "/app", "egg-bench-tb-demo-r1", "pi"]
    assert "--session-dir" in agent_cmd
    assert "--no-extensions" in agent_cmd
    assert "--no-mcp" in agent_cmd
    assert agent_cmd[-2:] == ["-p", "Solve it"]

    cp_cmd, exec_cmd = build_docker_grade_cmd(
        container_name="egg-bench-tb-demo-r1",
        hidden_tests_dir=hidden_tests,
        test_script="run-tests.sh",
    )
    assert cp_cmd == [
        "docker",
        "cp",
        str(hidden_tests.resolve()),
        "egg-bench-tb-demo-r1:/tests",
    ]
    assert exec_cmd == [
        "docker",
        "exec",
        "-w",
        "/app",
        "-e",
        "TEST_DIR=/tests",
        "egg-bench-tb-demo-r1",
        "bash",
        "/tests/run-tests.sh",
    ]

    assert build_docker_rm_cmd("egg-bench-tb-demo-r1") == [
        "docker",
        "rm",
        "-f",
        "egg-bench-tb-demo-r1",
    ]


def test_host_mode_end_to_end_grading_with_hidden_verifier(tmp_path: Path) -> None:
    tb_src = _create_mock_tb_task_dir(tmp_path / "host-smoke")
    yaml_path = TerminalBenchAdapter.import_task(tb_src, tmp_path / "tasks")
    task = load_task(str(yaml_path))
    task.raw["execution_mode"] = "host"

    adapter = TerminalBenchAdapter()
    assert adapter.supports_host_pi(task) is True

    run_dir = tmp_path / "runs" / "host-run-1"
    prepared = adapter.prepare(task, run_dir, _make_profile())
    assert adapter.supports_host_pi() is True
    assert adapter.execute_agent(task, prepared, _make_profile(), timeout_sec=60) is None

    # Before grading, hidden tests and solution are NOT in workspace
    assert (prepared.workspace_dir / "starter.txt").exists()
    assert not (prepared.workspace_dir / "tests").exists()
    assert not (prepared.workspace_dir / "solution.sh").exists()

    # 1. Grade before agent solves task -> partial pytest (1/2 passed), binary fail (0.0)
    fail_grade = adapter.grade(task, prepared)
    assert fail_grade.integrity_ok is True
    assert fail_grade.passed is False
    assert fail_grade.primary_score == 0.0
    assert fail_grade.metrics["pytest_counts"]["passed"] == 1
    assert fail_grade.metrics["pytest_counts"]["failed"] == 1
    assert fail_grade.metrics["pytest_pass_rate"] == pytest.approx(0.5)

    # 2. Agent writes the expected solution artifact
    (prepared.workspace_dir / "answer.txt").write_text("42\n", encoding="utf-8")

    # Re-grade -> passes completely
    pass_grade = adapter.grade(task, prepared)
    assert pass_grade.integrity_ok is True
    assert pass_grade.passed is True
    assert pass_grade.primary_score == 1.0
    assert pass_grade.metrics["pytest_counts"]["passed"] == 2
    assert pass_grade.metrics["pytest_counts"]["failed"] == 0
    assert pass_grade.metrics["pytest_pass_rate"] == pytest.approx(1.0)
