"""Terminal-Bench 2.0 / Harbor benchmark adapter with strict hidden-verifier isolation."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from egg_bench.adapters.base import BenchmarkAdapter
from egg_bench.adapters.commit0 import parse_pytest_summary
from egg_bench.config import portable_path, repo_root
from egg_bench.models import AgentProfile, GradeResult, PreparedWorkspace, TaskSpec

_EXCLUDED_TOP_LEVEL = frozenset({"solution.sh", "solution.yaml", ".git"})


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip().lower()).strip("-._")
    return cleaned or "task"


def _docker_slug(task_id: str) -> str:
    leaf = task_id.split("/", 1)[1] if "/" in task_id else task_id
    return _slugify(leaf).replace("_", "-")


def _docker_tag_component(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip().lower()).strip("-.")
    return cleaned[:64] or "run"


def build_docker_build_cmd(
    build_ctx: Path,
    image_tag: str,
    dockerfile: str = "Dockerfile",
    build_args: dict[str, Any] | None = None,
) -> list[str]:
    """Construct the exact `docker build` command for a Terminal-Bench task."""
    cmd = ["docker", "build", "-t", image_tag]
    df_path = Path(build_ctx) / dockerfile
    cmd.extend(["-f", str(df_path)])
    for key, val in (build_args or {}).items():
        cmd.extend(["--build-arg", f"{key}={val}"])
    cmd.append(str(build_ctx))
    return cmd


def build_docker_run_cmd(
    image_tag: str,
    container_name: str,
    session_dir: Path,
    workdir: str = "/app",
    extra_run_args: list[str] | None = None,
    env: dict[str, str] | None = None,
    mount_workspace: Path | None = None,
    session_dir_in_container: str = "/egg-bench-sessions",
) -> list[str]:
    """Construct the exact detached `docker run` command with session-dir mount."""
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "-w",
        workdir,
        "-v",
        f"{Path(session_dir).resolve()}:{session_dir_in_container}",
    ]
    if mount_workspace is not None:
        cmd.extend(["-v", f"{Path(mount_workspace).resolve()}:{workdir}"])
    for key, val in (env or {}).items():
        cmd.extend(["-e", f"{key}={val}"])
    for arg in (extra_run_args or []):
        cmd.append(str(arg))
    cmd.extend([image_tag, "sleep", "infinity"])
    return cmd


def build_docker_agent_cmd(
    container_name: str,
    profile: AgentProfile,
    prompt: str,
    workdir: str = "/app",
    session_dir_in_container: str = "/egg-bench-sessions",
) -> list[str]:
    """Construct the `docker exec` command that launches headless Pi inside the container."""
    full_prompt = f"{profile.prompt_prefix}\n\n{prompt}".strip() if profile.prompt_prefix else prompt
    cmd = [
        "docker",
        "exec",
        "-w",
        workdir,
        container_name,
        "pi",
        "--session-dir",
        session_dir_in_container,
        "--model",
        profile.model,
        "--thinking",
        profile.thinking,
    ]
    if profile.no_extensions:
        cmd.append("--no-extensions")
    if profile.no_mcp:
        cmd.append("--no-mcp")
    for ext in profile.extensions:
        cmd.extend(["--extension", ext])
    for extra in profile.extra_pi_args:
        cmd.append(str(extra))
    cmd.extend(["-p", full_prompt])
    return cmd


def build_docker_grade_cmd(
    container_name: str,
    hidden_tests_dir: Path,
    test_script: str = "run-tests.sh",
    container_tests_dir: str = "/tests",
    workdir: str = "/app",
) -> tuple[list[str], list[str]]:
    """Construct `(docker_cp_cmd, docker_exec_cmd)` for post-run hidden verifier grading."""
    cp_cmd = [
        "docker",
        "cp",
        str(Path(hidden_tests_dir).resolve()),
        f"{container_name}:{container_tests_dir}",
    ]
    script_target = f"{container_tests_dir.rstrip('/')}/{test_script.lstrip('/')}"
    if test_script.endswith(".py"):
        run_args = ["pytest", script_target]
    elif test_script == "pytest":
        run_args = ["pytest", container_tests_dir]
    else:
        run_args = ["bash", script_target]

    exec_cmd = [
        "docker",
        "exec",
        "-w",
        workdir,
        "-e",
        f"TEST_DIR={container_tests_dir}",
        container_name,
        *run_args,
    ]
    return cp_cmd, exec_cmd


def build_docker_rm_cmd(container_name: str) -> list[str]:
    return ["docker", "rm", "-f", container_name]


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _copy_build_context(src_dir: Path, dst_dir: Path, tests_subdir: str) -> None:
    """Copy `src_dir` to `dst_dir`, strictly excluding hidden tests and oracle solutions."""
    excluded_top = set(_EXCLUDED_TOP_LEVEL) | {tests_subdir, "tests"}

    def _ignore(directory: str, names: list[str]) -> set[str]:
        cur = Path(directory).resolve()
        ignored: set[str] = set()
        if cur == src_dir.resolve():
            for name in names:
                if name in excluded_top:
                    ignored.add(name)
        for name in names:
            if name == "__pycache__":
                ignored.add(name)
        return ignored

    shutil.copytree(src_dir, dst_dir, ignore=_ignore)


class TerminalBenchAdapter(BenchmarkAdapter):
    """Adapter for Terminal-Bench 2.0 / Harbor tasks (Docker-isolated or host smoke mode)."""

    suite = "terminal_bench"

    def __init__(self) -> None:
        self._last_execution_mode: str = "docker"

    def supports_host_pi(self, task: TaskSpec | None = None) -> bool:
        """Return False in Docker mode (default), True in local `host` smoke-test mode."""
        if task is not None:
            mode = str(task.raw.get("execution_mode", "docker")).strip().lower()
            return mode == "host"
        return self._last_execution_mode == "host"

    def prepare(
        self,
        task: TaskSpec,
        run_dir: Path,
        profile: AgentProfile,
    ) -> PreparedWorkspace:
        task_dir_raw = str(task.raw.get("task_dir") or "").strip()
        if not task_dir_raw:
            raise ValueError(
                "Set task_dir in task YAML or run egg-bench import-tb <path>"
            )

        task_dir = Path(task_dir_raw).expanduser().resolve()
        if not task_dir.exists() or not task_dir.is_dir():
            raise FileNotFoundError(
                f"Terminal-Bench task_dir does not exist: {task_dir}. "
                "Set task_dir in task YAML or run egg-bench import-tb <path>"
            )

        execution_mode = str(task.raw.get("execution_mode", "docker")).strip().lower()
        if execution_mode not in ("docker", "host"):
            raise ValueError(
                f"Invalid execution_mode '{execution_mode}' for task '{task.id}'; expected 'docker' or 'host'."
            )
        self._last_execution_mode = execution_mode

        tests_subdir = str(task.raw.get("tests_subdir") or "tests").strip()
        test_script = str(task.raw.get("test_script") or "run-tests.sh").strip()
        dockerfile = str(task.raw.get("dockerfile") or "Dockerfile").strip()
        workdir = str(task.raw.get("workdir") or "/app").strip()
        tests_source_dir = task_dir / tests_subdir

        run_dir = Path(run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        build_ctx = run_dir / "build_ctx"
        if build_ctx.exists():
            shutil.rmtree(build_ctx)
        _copy_build_context(task_dir, build_ctx, tests_subdir=tests_subdir)

        workspace_dir = run_dir / "workspace"
        if workspace_dir.exists():
            shutil.rmtree(workspace_dir)
        if execution_mode == "host":
            shutil.copytree(build_ctx, workspace_dir)
        else:
            workspace_dir.mkdir(parents=True, exist_ok=True)

        session_dir = run_dir / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)

        slug = _docker_slug(task.id)
        run_id = _docker_tag_component(run_dir.name)
        image_tag = f"egg-bench-tb-{slug}:{run_id}"
        container_name = f"egg-bench-tb-{slug}-{run_id}"

        docker_build_cmd = build_docker_build_cmd(
            build_ctx=build_ctx,
            image_tag=image_tag,
            dockerfile=dockerfile,
            build_args=task.raw.get("docker_build_args") or {},
        )
        docker_run_cmd = build_docker_run_cmd(
            image_tag=image_tag,
            container_name=container_name,
            session_dir=session_dir,
            workdir=workdir,
            extra_run_args=list(task.raw.get("docker_run_args") or []),
            env=dict(profile.env),
        )
        docker_agent_cmd = build_docker_agent_cmd(
            container_name=container_name,
            profile=profile,
            prompt=task.prompt,
            workdir=workdir,
        )
        docker_cp_cmd, docker_grade_exec_cmd = build_docker_grade_cmd(
            container_name=container_name,
            hidden_tests_dir=tests_source_dir,
            test_script=test_script,
            workdir=workdir,
        )

        image_built = False
        if execution_mode == "docker" and bool(task.raw.get("build_during_prepare", False)):
            proc = subprocess.run(
                docker_build_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"docker build failed for {image_tag}: {proc.stderr.strip()}"
                )
            image_built = True

        metadata: dict[str, Any] = {
            "execution_mode": execution_mode,
            "task_dir": str(task_dir),
            "build_ctx": str(build_ctx),
            "hidden_tests_dir": str(tests_source_dir),
            "tests_subdir": tests_subdir,
            "test_script": test_script,
            "dockerfile": dockerfile,
            "workdir": workdir,
            "image_tag": image_tag,
            "container_name": container_name,
            "image_built": image_built,
            "container_started": False,
            "timed_out": False,
            "tests_injected": False,
            "planned_commands": {
                "build": docker_build_cmd,
                "run": docker_run_cmd,
                "agent": docker_agent_cmd,
                "grade_cp": docker_cp_cmd,
                "grade_exec": docker_grade_exec_cmd,
            },
        }

        return PreparedWorkspace(
            task_id=task.id,
            suite=self.suite,
            workspace_dir=workspace_dir,
            run_dir=run_dir,
            prompt=task.prompt,
            metadata=metadata,
        )

    def execute_agent(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
        profile: AgentProfile,
        timeout_sec: int,
        dry_run: bool = False,
    ) -> dict[str, Any] | None:
        execution_mode = str(
            prepared.metadata.get("execution_mode")
            or task.raw.get("execution_mode", "docker")
        ).strip().lower()
        if execution_mode == "host":
            return None

        session_dir = prepared.run_dir / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        build_ctx = Path(prepared.metadata["build_ctx"])
        hidden_tests_dir = Path(prepared.metadata["hidden_tests_dir"])
        image_tag = str(prepared.metadata["image_tag"])
        container_name = str(prepared.metadata["container_name"])
        dockerfile = str(prepared.metadata.get("dockerfile") or "Dockerfile")
        workdir = str(prepared.metadata.get("workdir") or "/app")
        test_script = str(prepared.metadata.get("test_script") or "run-tests.sh")

        build_cmd = build_docker_build_cmd(
            build_ctx=build_ctx,
            image_tag=image_tag,
            dockerfile=dockerfile,
            build_args=task.raw.get("docker_build_args") or {},
        )
        run_cmd = build_docker_run_cmd(
            image_tag=image_tag,
            container_name=container_name,
            session_dir=session_dir,
            workdir=workdir,
            extra_run_args=list(task.raw.get("docker_run_args") or []),
            env=dict(profile.env),
        )
        agent_cmd = build_docker_agent_cmd(
            container_name=container_name,
            profile=profile,
            prompt=prepared.prompt,
            workdir=workdir,
        )
        cp_cmd, grade_exec_cmd = build_docker_grade_cmd(
            container_name=container_name,
            hidden_tests_dir=hidden_tests_dir,
            test_script=test_script,
            workdir=workdir,
        )

        planned = {
            "build": build_cmd,
            "run": run_cmd,
            "agent": agent_cmd,
            "grade_cp": cp_cmd,
            "grade_exec": grade_exec_cmd,
        }
        prepared.metadata["planned_commands"] = planned

        if dry_run:
            return {
                "dry_run": True,
                "exit_code": 0,
                "timed_out": False,
                "wall_sec": 0.0,
                "command": agent_cmd,
                "planned_commands": planned,
            }

        # Verify Docker daemon is reachable
        try:
            info_proc = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Docker CLI ('docker') is not installed or not on PATH. "
                "Install/start Docker or set execution_mode: host for local smoke testing."
            ) from exc

        if info_proc.returncode != 0:
            raise RuntimeError(
                f"Docker daemon is not running or unreachable: {info_proc.stderr.strip()}"
            )

        t0 = time.monotonic()
        if not prepared.metadata.get("image_built"):
            build_proc = subprocess.run(
                build_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if build_proc.returncode != 0:
                raise RuntimeError(
                    f"Docker image build failed ({image_tag}): {build_proc.stderr.strip()}"
                )
            prepared.metadata["image_built"] = True

        # Ensure no stale container with the same name exists, then start fresh
        subprocess.run(
            build_docker_rm_cmd(container_name),
            capture_output=True,
            text=True,
            check=False,
        )
        start_proc = subprocess.run(
            run_cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if start_proc.returncode != 0:
            raise RuntimeError(
                f"Failed to start Docker container '{container_name}': {start_proc.stderr.strip()}"
            )
        prepared.metadata["container_started"] = True

        stdout_log = prepared.run_dir / "agent.stdout.log"
        stderr_log = prepared.run_dir / "agent.stderr.log"
        timed_out = False
        exit_code = 0

        with (
            stdout_log.open("w", encoding="utf-8") as out_f,
            stderr_log.open("w", encoding="utf-8") as err_f,
        ):
            proc = subprocess.Popen(
                agent_cmd,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            try:
                exit_code = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = 124
                _terminate_process_group(proc)
                subprocess.run(
                    build_docker_rm_cmd(container_name),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                prepared.metadata["container_started"] = False
                prepared.metadata["timed_out"] = True

        wall_sec = round(time.monotonic() - t0, 3)
        return {
            "dry_run": False,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "wall_sec": wall_sec,
            "command": agent_cmd,
            "stdout_log": str(stdout_log),
            "stderr_log": str(stderr_log),
            "planned_commands": planned,
        }

    def grade(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
    ) -> GradeResult:
        tests_subdir = str(
            prepared.metadata.get("tests_subdir")
            or task.raw.get("tests_subdir")
            or "tests"
        ).strip()
        test_script = str(
            prepared.metadata.get("test_script")
            or task.raw.get("test_script")
            or "run-tests.sh"
        ).strip()
        execution_mode = str(
            prepared.metadata.get("execution_mode")
            or task.raw.get("execution_mode", "docker")
        ).strip().lower()
        workdir = str(
            prepared.metadata.get("workdir")
            or task.raw.get("workdir")
            or "/app"
        ).strip()

        hidden_tests_raw = prepared.metadata.get("hidden_tests_dir")
        if hidden_tests_raw:
            hidden_tests_dir = Path(str(hidden_tests_raw)).expanduser().resolve()
        else:
            task_dir_raw = str(task.raw.get("task_dir") or "").strip()
            hidden_tests_dir = (Path(task_dir_raw).expanduser().resolve() / tests_subdir) if task_dir_raw else Path()

        integrity_ok = True
        integrity_issues: list[str] = []

        # Verify build_ctx did not leak hidden tests or oracle solution
        build_ctx_raw = prepared.metadata.get("build_ctx")
        if build_ctx_raw:
            build_ctx = Path(str(build_ctx_raw))
            if (build_ctx / tests_subdir).exists():
                integrity_ok = False
                integrity_issues.append(f"Hidden tests leaked into build_ctx: {tests_subdir}")
            if (build_ctx / "solution.sh").exists():
                integrity_ok = False
                integrity_issues.append("Oracle solution.sh leaked into build_ctx")

        if not hidden_tests_dir or not hidden_tests_dir.exists():
            integrity_ok = False
            integrity_issues.append(f"Hidden tests directory not found: {hidden_tests_dir}")
            return GradeResult(
                task_id=task.id,
                suite=self.suite,
                passed=False,
                primary_score=0.0,
                primary_metric_name="task_passed",
                integrity_ok=integrity_ok,
                integrity_issues=integrity_issues,
                metrics={"execution_mode": execution_mode},
                summary="Hidden tests directory missing",
            )

        if execution_mode == "host":
            return self._grade_host(
                task=task,
                prepared=prepared,
                hidden_tests_dir=hidden_tests_dir,
                tests_subdir=tests_subdir,
                test_script=test_script,
                integrity_ok=integrity_ok,
                integrity_issues=integrity_issues,
            )

        return self._grade_docker(
            task=task,
            prepared=prepared,
            hidden_tests_dir=hidden_tests_dir,
            test_script=test_script,
            workdir=workdir,
            integrity_ok=integrity_ok,
            integrity_issues=integrity_issues,
        )

    def _grade_host(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
        hidden_tests_dir: Path,
        tests_subdir: str,
        test_script: str,
        integrity_ok: bool,
        integrity_issues: list[str],
    ) -> GradeResult:
        workspace = Path(prepared.workspace_dir).resolve()
        if (workspace / "solution.sh").exists():
            integrity_ok = False
            integrity_issues.append("Oracle solution.sh present in host workspace")

        injected_tests_dir = workspace / tests_subdir
        if injected_tests_dir.exists():
            if not prepared.metadata.get("tests_injected"):
                shutil.rmtree(injected_tests_dir)
            else:
                shutil.rmtree(injected_tests_dir)

        shutil.copytree(hidden_tests_dir, injected_tests_dir)
        prepared.metadata["tests_injected"] = True

        script_path = injected_tests_dir / test_script
        if test_script == "pytest" or not script_path.exists():
            cmd = [sys.executable, "-m", "pytest", str(injected_tests_dir)]
        elif test_script.endswith(".py"):
            cmd = [sys.executable, "-m", "pytest", str(script_path)]
        else:
            cmd = ["bash", str(script_path)]

        env = dict(os.environ)
        env["TEST_DIR"] = str(injected_tests_dir)
        env["APP_DIR"] = str(workspace)
        # Ensure the active venv's bin directory (e.g. pytest) is available to run-tests.sh
        # Note: do NOT resolve() sys.executable because venv python is often a symlink to base python.
        venv_bin = str(Path(sys.executable).parent)
        env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"

        proc = subprocess.run(
            cmd,
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return self._finalize_grade(
            task=task,
            execution_mode="host",
            cmd=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            integrity_ok=integrity_ok,
            integrity_issues=integrity_issues,
        )

    def _grade_docker(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
        hidden_tests_dir: Path,
        test_script: str,
        workdir: str,
        integrity_ok: bool,
        integrity_issues: list[str],
    ) -> GradeResult:
        container_name = str(prepared.metadata.get("container_name") or "")
        if prepared.metadata.get("timed_out") or not prepared.metadata.get("container_started"):
            return GradeResult(
                task_id=task.id,
                suite=self.suite,
                passed=False,
                primary_score=0.0,
                primary_metric_name="task_passed",
                integrity_ok=integrity_ok,
                integrity_issues=integrity_issues,
                metrics={
                    "execution_mode": "docker",
                    "container_name": container_name,
                    "timed_out": bool(prepared.metadata.get("timed_out")),
                    "container_started": bool(prepared.metadata.get("container_started")),
                },
                summary="Container not running (timed out or not started)",
            )

        cp_cmd, exec_cmd = build_docker_grade_cmd(
            container_name=container_name,
            hidden_tests_dir=hidden_tests_dir,
            test_script=test_script,
            workdir=workdir,
        )
        cp_proc = subprocess.run(cp_cmd, capture_output=True, text=True, check=False)
        if cp_proc.returncode != 0:
            return GradeResult(
                task_id=task.id,
                suite=self.suite,
                passed=False,
                primary_score=0.0,
                primary_metric_name="task_passed",
                integrity_ok=integrity_ok,
                integrity_issues=integrity_issues,
                metrics={
                    "execution_mode": "docker",
                    "container_name": container_name,
                    "cp_cmd": cp_cmd,
                    "cp_stderr": cp_proc.stderr.strip(),
                },
                summary=f"Failed to inject hidden tests into container: {cp_proc.stderr.strip()}",
            )

        exec_proc = subprocess.run(exec_cmd, capture_output=True, text=True, check=False)
        return self._finalize_grade(
            task=task,
            execution_mode="docker",
            cmd=exec_cmd,
            returncode=exec_proc.returncode,
            stdout=exec_proc.stdout,
            stderr=exec_proc.stderr,
            integrity_ok=integrity_ok,
            integrity_issues=integrity_issues,
        )

    def _finalize_grade(
        self,
        task: TaskSpec,
        execution_mode: str,
        cmd: list[str],
        returncode: int,
        stdout: str,
        stderr: str,
        integrity_ok: bool,
        integrity_issues: list[str],
    ) -> GradeResult:
        combined = f"{stdout}\n{stderr}".strip()
        counts = parse_pytest_summary(combined)
        total_pytest = counts["passed"] + counts["failed"] + counts["errors"]
        pytest_fraction: float | None = (
            round(counts["passed"] / total_pytest, 6) if total_pytest > 0 else None
        )

        passed = integrity_ok and returncode == 0
        primary_score = 1.0 if passed else 0.0

        metrics: dict[str, Any] = {
            "execution_mode": execution_mode,
            "grade_cmd": cmd,
            "exit_code": returncode,
            "pytest_counts": counts,
            "pytest_pass_rate": pytest_fraction,
            "output_tail": combined[-2000:],
        }

        summary_parts = [f"exit_code={returncode}"]
        if pytest_fraction is not None:
            summary_parts.append(
                f"pytest={counts['passed']}/{total_pytest} ({pytest_fraction:.3f})"
            )
        if not integrity_ok:
            summary_parts.append("INTEGRITY_FAILED")

        return GradeResult(
            task_id=task.id,
            suite=self.suite,
            passed=passed,
            primary_score=primary_score,
            primary_metric_name="task_passed",
            integrity_ok=integrity_ok,
            integrity_issues=integrity_issues,
            metrics=metrics,
            summary=", ".join(summary_parts),
        )

    def cleanup(self, prepared: PreparedWorkspace) -> None:
        execution_mode = str(prepared.metadata.get("execution_mode") or "docker").lower()
        container_name = str(prepared.metadata.get("container_name") or "").strip()
        if execution_mode != "docker" or not container_name:
            return
        if not prepared.metadata.get("container_started"):
            return
        try:
            subprocess.run(
                build_docker_rm_cmd(container_name),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
        finally:
            prepared.metadata["container_started"] = False

    @classmethod
    def import_task(
        cls,
        source_task_dir: Path,
        tasks_root: Path,
        task_id: str | None = None,
        out_path: Path | None = None,
    ) -> Path:
        """Import a Terminal-Bench / Harbor task directory into an egg-bench task YAML."""
        src = Path(source_task_dir).expanduser().resolve()
        if not src.exists() or not src.is_dir():
            raise FileNotFoundError(f"Terminal-Bench source task directory not found: {src}")

        task_yaml_path = src / "task.yaml"
        instruction_md_path = src / "instruction.md"

        meta: dict[str, Any] = {}
        if task_yaml_path.exists():
            loaded = yaml.safe_load(task_yaml_path.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected YAML mapping in {task_yaml_path}")
            meta = loaded

        prompt = str(meta.get("instruction") or "").strip()
        if not prompt and instruction_md_path.exists():
            prompt = instruction_md_path.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError(
                f"Neither 'task.yaml' (with 'instruction') nor non-empty 'instruction.md' found in {src}"
            )

        if task_id:
            cleaned_id = task_id.strip()
            if "/" in cleaned_id:
                final_task_id = cleaned_id
                slug = _slugify(cleaned_id.split("/", 1)[1])
            else:
                slug = _slugify(cleaned_id)
                final_task_id = f"terminal_bench/{slug}"
        else:
            slug = _slugify(src.name)
            final_task_id = f"terminal_bench/{slug}"

        # Detect Dockerfile or docker-compose file
        dockerfile = "Dockerfile"
        for candidate in ("Dockerfile", "docker-compose.yaml", "docker-compose.yml"):
            if (src / candidate).exists():
                dockerfile = candidate
                break

        tests_subdir = "tests"
        test_script = "run-tests.sh"
        tests_path = src / tests_subdir
        if tests_path.is_dir():
            for script_candidate in ("run-tests.sh", "test.sh", "test_outputs.py"):
                if (tests_path / script_candidate).exists():
                    test_script = script_candidate
                    break

        timeout_raw = (
            meta.get("max_agent_timeout_sec")
            or meta.get("timeout_sec")
            or 14400
        )
        timeout_sec = max(1, int(float(timeout_raw)))

        first_line = prompt.splitlines()[0].strip()[:120]
        description = str(meta.get("description") or "").strip()
        if not description:
            cat = str(meta.get("category") or "").strip()
            diff = str(meta.get("difficulty") or "").strip()
            tags = ", ".join(x for x in (cat, diff) if x)
            suffix = f" ({tags})" if tags else ""
            description = f"Terminal-Bench — {first_line}{suffix}"

        if out_path is not None:
            dest = Path(out_path)
        else:
            root = Path(tasks_root)
            tb_dir = root if root.name == "terminal_bench" else root / "terminal_bench"
            dest = tb_dir / f"{slug}.yaml"

        egg_root = repo_root()
        try:
            dest.expanduser().resolve().relative_to(egg_root)
            task_dir_value = portable_path(src, root=egg_root)
        except ValueError:
            task_dir_value = str(src)

        doc: dict[str, Any] = {
            "id": final_task_id,
            "suite": cls.suite,
            "description": description,
            "task_dir": task_dir_value,
            "dockerfile": dockerfile,
            "workdir": str(meta.get("workdir") or "/app"),
            "tests_subdir": tests_subdir,
            "test_script": test_script,
            "docker_build_args": {},
            "docker_run_args": [],
            "timeout_sec": timeout_sec,
        }
        if meta.get("category"):
            doc["category"] = str(meta["category"]).strip()
        if meta.get("difficulty"):
            doc["difficulty"] = str(meta["difficulty"]).strip()
        doc["prompt"] = prompt

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return dest
