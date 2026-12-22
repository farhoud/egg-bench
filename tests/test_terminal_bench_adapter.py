"""Unit tests for TerminalBenchAdapter: import, isolation, Docker commands, and host grading."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from egg_bench.adapters.terminal_bench import (
    TerminalBenchAdapter,
    _parse_reward_value,
    build_docker_agent_cmd,
    build_docker_build_cmd,
    build_docker_export_workspace_cmd,
    build_docker_grade_cmd,
    build_docker_overlay_dockerfile,
    build_docker_rm_cmd,
    build_docker_run_cmd,
)
from egg_bench.config import load_profile, load_task, repo_root
from egg_bench.docker_runtime import (
    CONTAINER_EGG_MIND_DIR,
    CONTAINER_PI_AGENT,
    CONTAINER_REGGIELLM_DIR,
    CONTAINER_SUBZERO_EXT,
)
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
    assert planned["export_workspace"] == [
        "docker",
        "cp",
        f"{prepared.metadata['container_name']}:/app/.",
        str(prepared.workspace_dir.resolve()),
    ]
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

    assert build_docker_export_workspace_cmd("egg-bench-tb-demo-r1", "/app", tmp_path / "ws") == [
        "docker",
        "cp",
        "egg-bench-tb-demo-r1:/app/.",
        str((tmp_path / "ws").resolve()),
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


def test_terminal_bench_uses_overlay_image_sterile_pi_agent_env_and_rpc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "sk-tb-reggiellm-secret-never-log"
    monkeypatch.setenv("QOHERENT_API_KEY", secret_key)

    overlay_text = build_docker_overlay_dockerfile(
        base_image="egg-bench-tb-mips:r1-base",
        agent_image="egg-bench-agent:latest",
    )
    assert "FROM egg-bench-agent:latest AS egg-bench-agent" in overlay_text
    assert "FROM egg-bench-tb-mips:r1-base" in overlay_text
    assert "COPY --from=egg-bench-agent /opt/egg-bench-pi /opt/egg-bench-pi" in overlay_text
    assert "COPY --from=egg-bench-agent /usr/local/bin/egg_mind /usr/local/bin/egg_mind" in overlay_text
    assert "COPY --from=egg-bench-agent /opt/reggiellm-pi /opt/reggiellm-pi" in overlay_text
    assert "/usr/local/bin/node" not in overlay_text

    tb_src = _create_mock_tb_task_dir(tmp_path / "make-mips")
    yaml_path = TerminalBenchAdapter.import_task(tb_src, tmp_path / "tasks")
    task = load_task(str(yaml_path))

    eggmind = load_profile("eggmind-spec", root=repo_root())
    vanilla = load_profile("vanilla", root=repo_root())
    adapter = TerminalBenchAdapter()

    run_dir = tmp_path / "runs" / "tb-eggmind"
    prepared = adapter.prepare(task, run_dir, eggmind)
    assert (run_dir / "overlay_ctx" / "Dockerfile").is_file()
    assert (run_dir / "pi-agent" / "settings.json").is_file()
    settings = (run_dir / "pi-agent" / "settings.json").read_text(encoding="utf-8")
    assert CONTAINER_REGGIELLM_DIR in settings
    assert "compound-engineering-plugin" not in settings

    exec_res = adapter.execute_agent(task, prepared, eggmind, timeout_sec=600, dry_run=True)
    assert exec_res is not None
    planned = exec_res["planned_commands"]
    assert planned["build"][:3] == ["docker", "build", "-t"]
    assert planned["build"][3].endswith("-base")
    assert planned["build_overlay"][:3] == ["docker", "build", "-t"]
    assert planned["build_overlay"][3] == prepared.metadata["image_tag"]

    # Secret forwarded by name only, never logged in planned commands
    assert secret_key not in " ".join(planned["run"])
    assert "QOHERENT_API_KEY" in planned["run"]
    assert f"{(run_dir / 'pi-agent').resolve()}:{CONTAINER_PI_AGENT}" in planned["run"]
    assert "--add-host=host.docker.internal:host-gateway" in planned["run"]

    # Agent command uses `docker exec -i` + RPC + container paths + coordinator skill
    agent_cmd = planned["agent"]
    assert agent_cmd[:3] == ["docker", "exec", "-i"]
    assert "--mode" in agent_cmd and "rpc" in agent_cmd
    assert f"{CONTAINER_EGG_MIND_DIR}/extensions/pi/index.mjs" in agent_cmd
    assert CONTAINER_SUBZERO_EXT in agent_cmd
    assert f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-coordinator" in agent_cmd
    assert "--exclude-tools" in agent_cmd

    # Dockerized subzero.yaml prepared for injection into TB container
    sz_path = prepared.workspace_dir / ".agents" / "subzero.yaml"
    assert sz_path.is_file()
    assert f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-builder" in sz_path.read_text(encoding="utf-8")

    # Vanilla gets --no-skills and zero egg-mind/subzero extensions
    v_run_dir = tmp_path / "runs" / "tb-vanilla"
    v_prepared = adapter.prepare(task, v_run_dir, vanilla)
    v_exec = adapter.execute_agent(task, v_prepared, vanilla, timeout_sec=600, dry_run=True)
    assert v_exec is not None
    v_agent = v_exec["planned_commands"]["agent"]
    assert "--no-skills" in v_agent
    assert CONTAINER_SUBZERO_EXT not in v_agent
    assert f"{CONTAINER_EGG_MIND_DIR}/extensions/pi/index.mjs" not in v_agent


def test_harbor_v2_layout_auto_fetch_and_reward_grading(tmp_path: Path) -> None:
    """Verify Harbor 2.0 (`environment/Dockerfile`, `solution/`, `instruction.md`, `tests/test.sh`) + sparse auto-fetch."""
    upstream_repo = tmp_path / "upstream-tb2"
    task_root = upstream_repo / "demo-mips"
    (task_root / "environment").mkdir(parents=True)
    (task_root / "tests").mkdir(parents=True)
    (task_root / "solution").mkdir(parents=True)

    (task_root / "instruction.md").write_text(
        "Official Harbor 2.0 prompt: write `/workspace/out.txt`.\n",
        encoding="utf-8",
    )
    (task_root / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "WORKDIR /workspace\n"
        "COPY data.bin /workspace/data.bin\n",
        encoding="utf-8",
    )
    (task_root / "environment" / "data.bin").write_bytes(b"ELF-DEMO")
    (task_root / "solution" / "solve.sh").write_text("#!/bin/sh\necho secret\n", encoding="utf-8")
    (task_root / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8")

    def _git(*args: str) -> None:
        subprocess.run(["git", "-C", str(upstream_repo), *args], check=True, capture_output=True)

    _git("init", "-b", "main")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")
    _git("add", ".")
    _git("commit", "-m", "add harbor task")

    cache_dest = tmp_path / "cached-tb" / "demo-mips"
    task = TaskSpec(
        id="terminal_bench/demo-mips",
        suite="terminal_bench",
        description="Harbor v2 demo",
        prompt="fallback prompt",
        raw={
            "task_dir": str(cache_dest),
            "repo_url": str(upstream_repo),
            "repo_ref": "main",
            "repo_subdir": "demo-mips",
            "auto_prepare": True,
            "use_upstream_prompt": True,
            "dockerfile": "environment/Dockerfile",
            "workdir": "auto",
            "tests_subdir": "tests",
            "test_script": "test.sh",
        },
    )

    adapter = TerminalBenchAdapter()
    prepared = adapter.prepare(task, tmp_path / "runs" / "harbor-1", _make_profile())

    # Sparse auto-fetch populated cache_dest cleanly
    assert (cache_dest / "environment" / "Dockerfile").is_file()
    assert (cache_dest / "tests" / "test.sh").is_file()

    # Official Harbor instruction.md & WORKDIR were picked up automatically
    assert "Official Harbor 2.0 prompt" in prepared.prompt
    assert prepared.metadata["workdir"] == "/workspace"
    assert prepared.metadata["dockerfile"] == "Dockerfile"
    assert prepared.metadata["test_script"] == "test.sh"

    # Build context contains ONLY `environment/` contents — zero `tests/` or `solution/` leakage!
    build_ctx = Path(prepared.metadata["build_ctx"])
    assert (build_ctx / "Dockerfile").is_file()
    assert (build_ctx / "data.bin").is_file()
    assert not (build_ctx / "tests").exists()
    assert not (build_ctx / "solution").exists()

    # Reward parsing & _finalize_grade honor Harbor reward.txt cleanly
    assert _parse_reward_value("1\n") == 1.0
    assert _parse_reward_value("0\n") == 0.0
    assert _parse_reward_value("0.5") == 0.5
    g_pass = adapter._finalize_grade(task, "docker", ["bash"], 1, "", "", True, [], reward_value=1.0)
    assert g_pass.passed is True and g_pass.primary_score == 1.0 and g_pass.metrics["verifier_reward"] == 1.0
    g_fail = adapter._finalize_grade(task, "docker", ["bash"], 0, "", "", True, [], reward_value=0.0)
    assert g_fail.passed is False and g_fail.primary_score == 0.0
