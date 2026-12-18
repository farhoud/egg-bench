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
from egg_bench.docker_runtime import (
    CONTAINER_EGG_MIND_BIN,
    CONTAINER_EGG_MIND_DIR,
    CONTAINER_PI_AGENT,
    CONTAINER_SUBZERO_EXT,
    DEFAULT_DOCKER_IMAGE,
    _is_secret_env_name,
    _uses_egg_mind,
    dockerize_profile,
    prepare_isolated_pi_agent_dir,
    resolve_docker_extra_hosts,
    resolve_runtime_env,
    rewrite_loopback_url_for_docker,
)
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


def build_docker_overlay_dockerfile(
    base_image: str,
    agent_image: str = DEFAULT_DOCKER_IMAGE,
) -> str:
    """Generate a lightweight overlay Dockerfile layering the isolated Pi agent runtime
    onto an untouched Terminal-Bench task image without overwriting the task's Node/Python/OS."""
    return (
        f"FROM {agent_image} AS egg-bench-agent\n"
        f"FROM {base_image}\n"
        "\n"
        "COPY --from=egg-bench-agent /opt/egg-bench-pi /opt/egg-bench-pi\n"
        "COPY --from=egg-bench-agent /usr/local/bin/egg_mind /usr/local/bin/egg_mind\n"
        "COPY --from=egg-bench-agent /opt/egg-mind /opt/egg-mind\n"
        "COPY --from=egg-bench-agent /opt/subzero /opt/subzero\n"
        "COPY --from=egg-bench-agent /opt/reggiellm-pi /opt/reggiellm-pi\n"
        "COPY --from=egg-bench-agent /root/.agents/subzero.yaml /root/.agents/subzero.yaml\n"
        "\n"
        "RUN ln -sf /opt/egg-bench-pi/bin/pi /usr/local/bin/pi && \\\n"
        "    mkdir -p /pi-agent /egg-bench-sessions /root/.agents\n"
        "\n"
        "ENV PI_CODING_AGENT_DIR=/pi-agent \\\n"
        "    EGG_MIND_DIR=/opt/egg-mind \\\n"
        "    EGG_MIND_BIN=/usr/local/bin/egg_mind \\\n"
        "    SUBZERO_EXT=/opt/subzero/dist-pi-package/dist/pi-extension.js \\\n"
        "    REGGIELLM_PI_NO_OUTAGE_PROMPT=1 \\\n"
        "    REGGIELLM_PI_NO_UPDATE_CHECK=1 \\\n"
        "    PI_TELEMETRY=0\n"
    )


def build_docker_overlay_build_cmd(
    overlay_dir: Path,
    image_tag: str,
) -> list[str]:
    """Construct the `docker build` command for the TB agent overlay image."""
    return [
        "docker",
        "build",
        "-t",
        image_tag,
        "-f",
        str(Path(overlay_dir) / "Dockerfile"),
        str(overlay_dir),
    ]


def build_docker_run_cmd(
    image_tag: str,
    container_name: str,
    session_dir: Path,
    workdir: str = "/app",
    extra_run_args: list[str] | None = None,
    env: dict[str, str] | None = None,
    mount_workspace: Path | None = None,
    session_dir_in_container: str = "/egg-bench-sessions",
    pi_agent_dir: Path | None = None,
    forwarded_keys: list[str] | None = None,
    network: str | None = None,
    add_host_gateway: bool = False,
) -> list[str]:
    """Construct the exact detached `docker run` command with session-dir and sterile pi-agent mounts."""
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
    if add_host_gateway and not (network and network.strip().lower() == "host"):
        cmd.append("--add-host=host.docker.internal:host-gateway")
    if network and network.strip():
        cmd.extend(["--network", network.strip()])
    if pi_agent_dir is not None:
        cmd.extend(["-v", f"{Path(pi_agent_dir).resolve()}:{CONTAINER_PI_AGENT}"])
        cmd.extend(["-e", f"PI_CODING_AGENT_DIR={CONTAINER_PI_AGENT}"])
    if mount_workspace is not None:
        cmd.extend(["-v", f"{Path(mount_workspace).resolve()}:{workdir}"])
    seen_env: set[str] = {"PI_CODING_AGENT_DIR"} if pi_agent_dir is not None else set()
    for key, val in (env or {}).items():
        if key in seen_env:
            continue
        seen_env.add(key)
        cmd.extend(["-e", f"{key}={val}"])
    for key in (forwarded_keys or []):
        if key in seen_env:
            continue
        seen_env.add(key)
        if _is_secret_env_name(key):
            cmd.extend(["-e", key])
        else:
            val = (env or {}).get(key)
            if val is not None:
                cmd.extend(["-e", f"{key}={val}"])
            else:
                cmd.extend(["-e", key])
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
    use_container_runtime: bool = False,
) -> list[str]:
    """Construct the `docker exec` command that launches headless Pi inside the container."""
    eff_profile = dockerize_profile(profile) if use_container_runtime else profile
    mode = (eff_profile.launch_mode or "print").strip().lower()
    full_prompt = (
        f"{eff_profile.prompt_prefix}\n\n{prompt}".strip()
        if eff_profile.prompt_prefix
        else prompt
    )

    cmd = ["docker", "exec"]
    if use_container_runtime and mode == "rpc":
        cmd.append("-i")
    cmd.extend(
        [
            "-w",
            workdir,
            container_name,
            "pi",
            "--session-dir",
            session_dir_in_container,
            "--model",
            eff_profile.model,
            "--thinking",
            eff_profile.thinking,
        ]
    )
    if eff_profile.no_extensions:
        cmd.append("--no-extensions")
    if eff_profile.no_mcp:
        cmd.append("--no-mcp")
    for ext in eff_profile.extensions:
        cmd.extend(["--extension", ext])
    if use_container_runtime:
        if _uses_egg_mind(eff_profile):
            cmd.extend(["--skill", f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-coordinator"])
        else:
            cmd.append("--no-skills")
        if eff_profile.exclude_tools:
            patterns = [t.strip() for t in eff_profile.exclude_tools if t and t.strip()]
            if patterns:
                cmd.extend(["--exclude-tools", ",".join(patterns)])
    for extra in eff_profile.extra_pi_args:
        cmd.append(str(extra))
    if use_container_runtime and mode == "rpc":
        cmd.extend(["--mode", "rpc"])
    else:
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
        pi_agent_dir = run_dir / "pi-agent"
        prepare_isolated_pi_agent_dir(pi_agent_dir, profile, runtime="docker")

        slug = _docker_slug(task.id)
        run_id = _docker_tag_component(run_dir.name)
        base_image_tag = f"egg-bench-tb-{slug}:{run_id}-base"
        image_tag = f"egg-bench-tb-{slug}:{run_id}"
        container_name = f"egg-bench-tb-{slug}-{run_id}"
        agent_image = (profile.docker_image or DEFAULT_DOCKER_IMAGE).strip()

        overlay_dir = run_dir / "overlay_ctx"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        (overlay_dir / "Dockerfile").write_text(
            build_docker_overlay_dockerfile(base_image=base_image_tag, agent_image=agent_image),
            encoding="utf-8",
        )

        docker_build_cmd = build_docker_build_cmd(
            build_ctx=build_ctx,
            image_tag=base_image_tag,
            dockerfile=dockerfile,
            build_args=task.raw.get("docker_build_args") or {},
        )
        docker_overlay_build_cmd = build_docker_overlay_build_cmd(
            overlay_dir=overlay_dir,
            image_tag=image_tag,
        )
        container_env_fixed = {
            "EGG_MIND_DIR": CONTAINER_EGG_MIND_DIR,
            "EGG_MIND_BIN": CONTAINER_EGG_MIND_BIN,
            "SUBZERO_EXT": CONTAINER_SUBZERO_EXT,
            "REGGIELLM_PI_NO_OUTAGE_PROMPT": "1",
            "REGGIELLM_PI_NO_UPDATE_CHECK": "1",
            "PI_TELEMETRY": "0",
        }
        docker_run_cmd = build_docker_run_cmd(
            image_tag=image_tag,
            container_name=container_name,
            session_dir=session_dir,
            workdir=workdir,
            extra_run_args=list(task.raw.get("docker_run_args") or []),
            env=container_env_fixed,
            pi_agent_dir=pi_agent_dir,
            network=profile.docker_network,
            add_host_gateway=True,
        )
        docker_agent_cmd = build_docker_agent_cmd(
            container_name=container_name,
            profile=profile,
            prompt=task.prompt,
            workdir=workdir,
            use_container_runtime=True,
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
                    f"docker build failed for {base_image_tag}: {proc.stderr.strip()}"
                )
            ov_proc = subprocess.run(
                docker_overlay_build_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if ov_proc.returncode != 0:
                raise RuntimeError(
                    f"docker overlay build failed for {image_tag} (ensure '{agent_image}' is built via `egg-bench docker-build`): {ov_proc.stderr.strip()}"
                )
            image_built = True

        metadata: dict[str, Any] = {
            "execution_mode": execution_mode,
            "task_dir": str(task_dir),
            "build_ctx": str(build_ctx),
            "overlay_dir": str(overlay_dir),
            "pi_agent_dir": str(pi_agent_dir),
            "hidden_tests_dir": str(tests_source_dir),
            "tests_subdir": tests_subdir,
            "test_script": test_script,
            "dockerfile": dockerfile,
            "workdir": workdir,
            "base_image_tag": base_image_tag,
            "image_tag": image_tag,
            "agent_image": agent_image,
            "container_name": container_name,
            "image_built": image_built,
            "container_started": False,
            "timed_out": False,
            "tests_injected": False,
            "planned_commands": {
                "build": docker_build_cmd,
                "build_overlay": docker_overlay_build_cmd,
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

        from egg_bench.runner import compose_prompt, run_pi_headless, write_subzero_config

        session_dir = prepared.run_dir / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        pi_agent_dir = Path(
            str(prepared.metadata.get("pi_agent_dir") or (prepared.run_dir / "pi-agent"))
        )
        prepare_isolated_pi_agent_dir(pi_agent_dir, profile, runtime="docker")

        build_ctx = Path(prepared.metadata["build_ctx"])
        hidden_tests_dir = Path(prepared.metadata["hidden_tests_dir"])
        base_image_tag = str(
            prepared.metadata.get("base_image_tag")
            or f"{prepared.metadata['image_tag']}-base"
        )
        image_tag = str(prepared.metadata["image_tag"])
        agent_image = (profile.docker_image or str(prepared.metadata.get("agent_image") or DEFAULT_DOCKER_IMAGE)).strip()
        container_name = str(prepared.metadata["container_name"])
        dockerfile = str(prepared.metadata.get("dockerfile") or "Dockerfile")
        workdir = str(prepared.metadata.get("workdir") or "/app")
        test_script = str(prepared.metadata.get("test_script") or "run-tests.sh")

        overlay_dir = Path(
            str(prepared.metadata.get("overlay_dir") or (prepared.run_dir / "overlay_ctx"))
        )
        overlay_dir.mkdir(parents=True, exist_ok=True)
        (overlay_dir / "Dockerfile").write_text(
            build_docker_overlay_dockerfile(base_image=base_image_tag, agent_image=agent_image),
            encoding="utf-8",
        )

        # Resolve `.env` (requires QOHERENT_API_KEY for qoherent/* models when not dry-run)
        runtime_env, forwarded_keys = resolve_runtime_env(
            profile,
            require_key=not dry_run,
        )
        net_mode = (profile.docker_network or "").strip()
        if "QOHERENT_BASE_URL" in runtime_env:
            runtime_env["QOHERENT_BASE_URL"] = rewrite_loopback_url_for_docker(
                runtime_env["QOHERENT_BASE_URL"],
                docker_network=net_mode,
            )
        sub_env = dict(os.environ)
        sub_env.update(runtime_env)

        # Materialize dockerized `.agents/subzero.yaml` locally so it can be copied into the TB container
        docker_prof = dockerize_profile(profile)
        tb_subzero_host_path = write_subzero_config(prepared.workspace_dir, docker_prof)

        container_env_fixed = {
            "EGG_MIND_DIR": CONTAINER_EGG_MIND_DIR,
            "EGG_MIND_BIN": CONTAINER_EGG_MIND_BIN,
            "SUBZERO_EXT": CONTAINER_SUBZERO_EXT,
            "REGGIELLM_PI_NO_OUTAGE_PROMPT": "1",
            "REGGIELLM_PI_NO_UPDATE_CHECK": "1",
            "PI_TELEMETRY": "0",
        }
        non_secret_forwarded = {
            k: runtime_env[k]
            for k in forwarded_keys
            if k in runtime_env and not _is_secret_env_name(k) and k not in container_env_fixed
        }
        secret_forwarded = [k for k in forwarded_keys if _is_secret_env_name(k)]
        merged_non_secret = {**container_env_fixed, **non_secret_forwarded}

        full_prompt = compose_prompt(profile, task, prepared)

        build_cmd = build_docker_build_cmd(
            build_ctx=build_ctx,
            image_tag=base_image_tag,
            dockerfile=dockerfile,
            build_args=task.raw.get("docker_build_args") or {},
        )
        build_overlay_cmd = build_docker_overlay_build_cmd(
            overlay_dir=overlay_dir,
            image_tag=image_tag,
        )
        tb_extra_run_args = list(task.raw.get("docker_run_args") or [])
        if net_mode.lower() != "host":
            tb_extra_run_args.extend(resolve_docker_extra_hosts(runtime_env))

        run_cmd = build_docker_run_cmd(
            image_tag=image_tag,
            container_name=container_name,
            session_dir=session_dir,
            workdir=workdir,
            extra_run_args=tb_extra_run_args,
            env=merged_non_secret,
            pi_agent_dir=pi_agent_dir,
            forwarded_keys=secret_forwarded,
            network=profile.docker_network,
            add_host_gateway=True,
        )
        agent_cmd = build_docker_agent_cmd(
            container_name=container_name,
            profile=profile,
            prompt=full_prompt,
            workdir=workdir,
            use_container_runtime=True,
        )
        cp_cmd, grade_exec_cmd = build_docker_grade_cmd(
            container_name=container_name,
            hidden_tests_dir=hidden_tests_dir,
            test_script=test_script,
            workdir=workdir,
        )

        planned = {
            "build": build_cmd,
            "build_overlay": build_overlay_cmd,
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
                "notes": [f"tb_overlay_runtime={agent_image}"],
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
                    f"Docker task image build failed ({base_image_tag}): {build_proc.stderr.strip()}"
                )
            ov_proc = subprocess.run(
                build_overlay_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if ov_proc.returncode != 0:
                raise RuntimeError(
                    f"Docker overlay build failed ({image_tag}). "
                    f"Build '{agent_image}' first with `uv run egg-bench docker-build`: "
                    f"{ov_proc.stderr.strip()}"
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
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if start_proc.returncode != 0:
            raise RuntimeError(
                f"Failed to start Docker container '{container_name}': {start_proc.stderr.strip()}"
            )
        prepared.metadata["container_started"] = True

        # Inject dockerized `.agents/subzero.yaml` (and initialize git if worktree builders are configured)
        if tb_subzero_host_path is not None and tb_subzero_host_path.is_file():
            subprocess.run(
                ["docker", "exec", "-w", workdir, container_name, "mkdir", "-p", ".agents"],
                capture_output=True,
                text=True,
                check=False,
            )
            subprocess.run(
                [
                    "docker",
                    "cp",
                    str(tb_subzero_host_path),
                    f"{container_name}:{workdir.rstrip('/')}/.agents/subzero.yaml",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            agents_cfg = (docker_prof.subzero_yaml or {}).get("agents") or {}
            uses_worktree = isinstance(agents_cfg, dict) and any(
                isinstance(a, dict) and str(a.get("workspace", "")).lower() == "worktree"
                for a in agents_cfg.values()
            )
            if uses_worktree:
                git_init_script = (
                    "if command -v git >/dev/null 2>&1 && ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then "
                    "git init -b main && git config user.name egg-bench && git config user.email egg-bench@local && "
                    "printf '.agents/subzero/\\n.egg-memory/\\n' >> .gitignore && "
                    "git add -A && git -c commit.gpgsign=false commit --allow-empty -m 'Terminal-Bench baseline'; "
                    "fi"
                )
                subprocess.run(
                    ["docker", "exec", "-w", workdir, container_name, "sh", "-c", git_init_script],
                    capture_output=True,
                    text=True,
                    check=False,
                )

        # Execute Pi over `docker exec -i` using our unified RPC loop (handles extension_ui_request + auto-continue)
        exec_stats: dict[str, object] = {}
        log_path = prepared.run_dir / "pi.log"
        exit_code, timed_out, _ = run_pi_headless(
            cmd=agent_cmd,
            cwd=prepared.run_dir,
            env=sub_env,
            timeout_sec=timeout_sec,
            launch_mode=profile.launch_mode,
            prompt=full_prompt,
            log_path=log_path,
            user_input_policy=profile.user_input_policy,
            max_auto_continues=profile.max_auto_continues,
            stats_out=exec_stats,
            idle_timeout_sec=profile.idle_timeout_sec,
            activity_paths=[session_dir],
        )
        if timed_out:
            subprocess.run(
                build_docker_rm_cmd(container_name),
                capture_output=True,
                text=True,
                check=False,
            )
            prepared.metadata["container_started"] = False
            prepared.metadata["timed_out"] = True
        else:
            # Copy subzero worker logs & egg-mind state out for unified telemetry accounting
            for rel_src, rel_dst in (
                (".agents/subzero", prepared.workspace_dir / ".agents"),
                (".egg-memory", prepared.workspace_dir),
            ):
                rel_dst.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [
                        "docker",
                        "cp",
                        f"{container_name}:{workdir.rstrip('/')}/{rel_src}",
                        str(rel_dst),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            # On native Linux, TB containers run as root; hand ownership of bind-mounted logs back to host UID
            if sys.platform.startswith("linux") and hasattr(os, "getuid") and os.getuid() != 0:
                uid, gid = os.getuid(), os.getgid()
                subprocess.run(
                    [
                        "docker",
                        "exec",
                        container_name,
                        "chown",
                        "-R",
                        f"{uid}:{gid}",
                        "/egg-bench-sessions",
                        CONTAINER_PI_AGENT,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )

        wall_sec = round(time.monotonic() - t0, 3)
        return {
            "dry_run": False,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "wall_sec": wall_sec,
            "command": agent_cmd,
            "log_path": str(log_path),
            "planned_commands": planned,
            "ui_requests_handled": int(exec_stats.get("ui_requests_handled", 0) or 0),
            "auto_continues_used": int(exec_stats.get("auto_continues_used", 0) or 0),
            "auto_continue_reasons": list(exec_stats.get("auto_continue_reasons") or []),
            "timeout_reason": exec_stats.get("timeout_reason"),
            "notes": [f"tb_overlay_runtime={agent_image}"],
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

        timeout_raw = meta.get("max_agent_timeout_sec")
        if timeout_raw is None:
            timeout_raw = meta.get("timeout_sec", 0)
        timeout_sec = max(0, int(float(timeout_raw)))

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
