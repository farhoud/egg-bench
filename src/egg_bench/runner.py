"""Headless Pi runner (print/rpc), subzero config synthesis, process-group timeout, and batch execution."""

from __future__ import annotations

from collections.abc import Callable
import concurrent.futures
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

import yaml

from egg_bench.adapters.base import BenchmarkAdapter
from egg_bench.models import AgentProfile, GradeResult, PreparedWorkspace, RunResult, TaskSpec
from egg_bench.reporting import render_ab_markdown
from egg_bench.telemetry import collect_telemetry

_RUN_DIR_LOCK = threading.Lock()
_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def apply_parallelism_overrides(
    profile: AgentProfile,
    worker_parallel: int | None = None,
    model_parallel_overrides: dict[str, int] | None = None,
    model: str | None = None,
    thinking: str | None = None,
    timeout_sec: int | None = None,
) -> AgentProfile:
    """Return a copy of `profile` with CLI overrides applied and validated."""
    if worker_parallel is not None:
        if isinstance(worker_parallel, bool) or int(worker_parallel) < 1:
            raise ValueError(f"worker_parallel must be >= 1, got {worker_parallel!r}")
    if model_parallel_overrides is not None:
        for k, v in model_parallel_overrides.items():
            if isinstance(v, bool) or int(v) < 1:
                raise ValueError(f"model_parallel[{k!r}] must be >= 1, got {v!r}")
    if timeout_sec is not None:
        if isinstance(timeout_sec, bool) or int(timeout_sec) < 1:
            raise ValueError(f"timeout_sec must be >= 1, got {timeout_sec!r}")

    updated = copy.deepcopy(profile)
    if model is not None and model.strip():
        updated.model = model.strip()
    if thinking is not None and thinking.strip():
        updated.thinking = thinking.strip()
    if timeout_sec is not None:
        updated.timeout_sec = int(timeout_sec)
    if worker_parallel is not None:
        updated.worker_parallel = int(worker_parallel)
    if model_parallel_overrides:
        merged = dict(updated.model_parallel or {})
        for k, v in model_parallel_overrides.items():
            merged[str(k)] = int(v)
        updated.model_parallel = merged
    return updated


def write_subzero_config(workspace_dir: Path, profile: AgentProfile) -> Path | None:
    """Materialize `<workspace_dir>/.agents/subzero.yaml` with concurrency limits applied."""
    if profile.subzero_yaml is None:
        return None

    cfg = copy.deepcopy(profile.subzero_yaml)
    if not isinstance(cfg, dict):
        raise ValueError("profile.subzero_yaml must be a mapping when present")

    models_section = cfg.get("models")
    if models_section is None:
        models_section = {}
    elif not isinstance(models_section, dict):
        raise ValueError("subzero_yaml.models must be a mapping")

    existing_parallel = models_section.get("parallel") or {}
    if not isinstance(existing_parallel, dict):
        raise ValueError("subzero_yaml.models.parallel must be a mapping")

    parallel_map: dict[str, int] = {}
    for k, v in existing_parallel.items():
        iv = int(v)
        if iv < 1:
            raise ValueError(f"subzero_yaml.models.parallel[{k!r}] must be >= 1")
        parallel_map[str(k)] = iv

    for k, v in (profile.model_parallel or {}).items():
        iv = int(v)
        if iv < 1:
            raise ValueError(f"profile.model_parallel[{k!r}] must be >= 1")
        parallel_map[str(k)] = iv

    if profile.worker_parallel is not None:
        wp = int(profile.worker_parallel)
        if wp < 1:
            raise ValueError(f"profile.worker_parallel must be >= 1, got {wp!r}")
        for k in list(parallel_map.keys()):
            parallel_map[k] = wp
        if profile.model and profile.model.strip():
            parallel_map[profile.model.strip()] = wp

    if parallel_map:
        models_section["parallel"] = parallel_map
        cfg["models"] = models_section

    out_path = workspace_dir / ".agents" / "subzero.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path


def build_pi_command(profile: AgentProfile, session_dir: Path, prompt: str) -> list[str]:
    """Build the exact `pi` CLI command line for print or rpc launch mode."""
    cmd: list[str] = ["pi", "--session-dir", str(session_dir)]
    if profile.model and profile.model.strip():
        cmd.extend(["--model", profile.model.strip()])
    if profile.thinking and profile.thinking.strip():
        cmd.extend(["--thinking", profile.thinking.strip()])
    if profile.no_mcp:
        cmd.append("--no-mcp")
    if profile.no_extensions:
        cmd.append("--no-extensions")
    for ext in profile.extensions:
        cmd.extend(["-e", ext])
    if profile.extra_pi_args:
        cmd.extend(profile.extra_pi_args)

    mode = profile.launch_mode.strip().lower()
    if mode == "rpc":
        cmd.extend(["--mode", "rpc"])
    elif mode == "print":
        cmd.extend(["-p", "--mode", "json", "--", prompt])
    else:
        raise ValueError(f"Unsupported launch_mode: {profile.launch_mode!r}")
    return cmd


def compose_prompt(profile: AgentProfile, task: TaskSpec, prepared: PreparedWorkspace) -> str:
    """Join profile prompt_prefix (if non-empty) and prepared task prompt."""
    prefix = (profile.prompt_prefix or "").strip()
    body = (prepared.prompt or task.prompt or "").strip()
    if prefix and body:
        return f"{prefix}\n\n{body}"
    return prefix or body


def _kill_process_group(proc: subprocess.Popen[bytes], grace_sec: float = 5.0) -> None:
    """Terminate an entire POSIX process group with SIGTERM -> grace -> SIGKILL."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.terminate()
        except ProcessLookupError:
            return

    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                return
        time.sleep(0.05)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass

    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def run_pi_headless(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int,
    launch_mode: str,
    prompt: str,
    log_path: Path,
) -> tuple[int, bool, float]:
    """Run Pi headlessly in its own POSIX process group with hard process-group timeout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = launch_mode.strip().lower()
    stdin_pipe = subprocess.PIPE if mode == "rpc" else subprocess.DEVNULL

    start_ts = time.monotonic()
    timed_out = False
    agent_end_event = threading.Event()
    stopped_after_agent_end = False

    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=stdin_pipe,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        def _stream_output() -> None:
            assert proc.stdout is not None
            try:
                for raw_line in iter(proc.stdout.readline, b""):
                    log_file.write(raw_line)
                    log_file.flush()
                    if mode == "rpc" and not agent_end_event.is_set():
                        stripped = raw_line.strip()
                        if stripped.startswith(b"{"):
                            try:
                                event = json.loads(stripped.decode("utf-8", errors="replace"))
                            except json.JSONDecodeError:
                                continue
                            if isinstance(event, dict) and event.get("type") == "agent_end":
                                agent_end_event.set()
            except ValueError:
                pass

        reader = threading.Thread(target=_stream_output, daemon=True)
        reader.start()

        try:
            if mode == "rpc" and proc.stdin is not None:
                payload = json.dumps({"type": "prompt", "message": prompt}) + "\n"
                try:
                    proc.stdin.write(payload.encode("utf-8"))
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass

            while True:
                if proc.poll() is not None:
                    break

                elapsed = time.monotonic() - start_ts
                remaining = float(timeout_sec) - elapsed
                if remaining <= 0:
                    timed_out = True
                    _kill_process_group(proc, grace_sec=5.0)
                    break

                if mode == "rpc" and agent_end_event.is_set():
                    if proc.stdin is not None and not proc.stdin.closed:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                    grace = min(5.0, max(0.5, remaining))
                    try:
                        proc.wait(timeout=grace)
                    except subprocess.TimeoutExpired:
                        stopped_after_agent_end = True
                        _kill_process_group(proc, grace_sec=2.0)
                    break

                step = min(0.1, remaining)
                if mode == "rpc":
                    agent_end_event.wait(timeout=step)
                else:
                    try:
                        proc.wait(timeout=step)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                _kill_process_group(proc, grace_sec=2.0)
            if proc.stdout is not None and not proc.stdout.closed:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            reader.join(timeout=2.0)

    wall_sec = round(time.monotonic() - start_ts, 3)
    rc = proc.returncode
    if timed_out:
        exit_code = rc if rc is not None else 124
    elif stopped_after_agent_end:
        exit_code = 0
    else:
        exit_code = rc if rc is not None else 0

    return exit_code, timed_out, wall_sec


def _make_task_slug(task: TaskSpec) -> str:
    raw_id = task.id
    prefix = f"{task.suite}/"
    if raw_id.startswith(prefix):
        raw_id = raw_id[len(prefix):]
    slug = _SLUG_RE.sub("-", raw_id).strip("-")
    return slug or "task"


def _allocate_run_dir(runs_root: Path, task: TaskSpec, profile: AgentProfile) -> tuple[str, Path]:
    runs_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    task_slug = _make_task_slug(task)
    prof_slug = _SLUG_RE.sub("-", profile.name).strip("-") or "profile"
    base_id = f"{ts}_{task.suite}_{task_slug}_{prof_slug}"

    with _RUN_DIR_LOCK:
        candidate_id = base_id
        candidate_dir = runs_root / candidate_id
        while candidate_dir.exists():
            candidate_id = f"{base_id}_{uuid.uuid4().hex[:6]}"
            candidate_dir = runs_root / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=False)
        return candidate_id, candidate_dir


def execute_single_run(
    task: TaskSpec,
    profile: AgentProfile,
    runs_root: Path,
    dry_run: bool = False,
    adapter: BenchmarkAdapter | None = None,
) -> RunResult:
    """Prepare, execute, grade, collect telemetry, save artifacts, and clean up a single run."""
    if adapter is None:
        from egg_bench.adapters import get_adapter

        adapter = get_adapter(task.suite)

    run_id, run_dir = _allocate_run_dir(runs_root, task, profile)
    session_dir = run_dir / "sessions"
    session_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now(timezone.utc).isoformat()
    prepared = adapter.prepare(task, run_dir, profile)

    try:
        full_prompt = compose_prompt(profile, task, prepared)
        effective_timeout = min(profile.timeout_sec, task.timeout_sec)
        cmd = build_pi_command(profile, session_dir, full_prompt)
        env = dict(os.environ)
        env.update(profile.env)
        notes: list[str] = []

        if adapter.supports_host_pi():
            write_subzero_config(prepared.workspace_dir, profile)
            if dry_run:
                exit_code, timed_out, wall_sec = 0, False, 0.0
                notes.append("dry_run")
            else:
                exit_code, timed_out, wall_sec = run_pi_headless(
                    cmd=cmd,
                    cwd=prepared.workspace_dir,
                    env=env,
                    timeout_sec=effective_timeout,
                    launch_mode=profile.launch_mode,
                    prompt=full_prompt,
                    log_path=run_dir / "pi.log",
                )
        else:
            exec_info = adapter.execute_agent(
                task,
                prepared,
                profile,
                effective_timeout,
                dry_run=dry_run,
            ) or {}
            exit_code = int(exec_info.get("exit_code", 0))
            timed_out = bool(exec_info.get("timed_out", False))
            wall_sec = float(exec_info.get("wall_sec", 0.0))
            if "command" in exec_info and exec_info["command"] is not None:
                cmd = [str(c) for c in exec_info["command"]]
            if "notes" in exec_info and exec_info["notes"]:
                notes.extend(str(n) for n in exec_info["notes"])
            if dry_run and "dry_run" not in notes:
                notes.append("dry_run")

        if dry_run:
            grade = GradeResult(
                task_id=task.id,
                suite=task.suite,
                passed=False,
                primary_score=0.0,
                primary_metric_name="dry_run",
                integrity_ok=True,
                summary="dry_run",
            )
        else:
            grade = adapter.grade(task, prepared)

        telemetry = collect_telemetry(
            session_dir,
            prepared.workspace_dir,
            egg_mind_bin=profile.env.get("EGG_MIND_BIN"),
        )
        finished_at = datetime.now(timezone.utc).isoformat()

        result = RunResult(
            run_id=run_id,
            task_id=task.id,
            suite=task.suite,
            profile=profile.name,
            started_at=started_at,
            finished_at=finished_at,
            wall_sec=wall_sec,
            exit_code=exit_code,
            timed_out=timed_out,
            workspace_dir=str(prepared.workspace_dir),
            run_dir=str(run_dir),
            grade=grade,
            telemetry=telemetry,
            command=cmd,
            notes=notes,
        )

        (run_dir / "result.json").write_text(
            json.dumps(result.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        (run_dir / "report.md").write_text(
            render_ab_markdown([result]),
            encoding="utf-8",
        )
        return result
    finally:
        adapter.cleanup(prepared)


def execute_batch(
    jobs: list[tuple[TaskSpec, AgentProfile]],
    runs_root: Path,
    max_parallel: int = 1,
    dry_run: bool = False,
    adapter_factory: Callable[[str], BenchmarkAdapter] | None = None,
) -> list[RunResult]:
    """Execute a batch of (task, profile) jobs sequentially (default) or in parallel, preserving order."""
    if isinstance(max_parallel, bool) or int(max_parallel) < 1:
        raise ValueError(f"max_parallel must be >= 1, got {max_parallel!r}")

    if not jobs:
        return []

    def _run_one(job: tuple[TaskSpec, AgentProfile]) -> RunResult:
        task, profile = job
        adapter = adapter_factory(task.suite) if adapter_factory is not None else None
        return execute_single_run(task, profile, runs_root, dry_run=dry_run, adapter=adapter)

    if max_parallel == 1:
        return [_run_one(job) for job in jobs]

    results: list[RunResult | None] = [None] * len(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel) as pool:
        future_to_idx = {pool.submit(_run_one, job): idx for idx, job in enumerate(jobs)}
        for fut in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[fut]
            results[idx] = fut.result()

    return [r for r in results if r is not None]
