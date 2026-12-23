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
from egg_bench.config import default_path_vars
from egg_bench.docker_runtime import (
    DEFAULT_DOCKER_IMAGE,
    _locate_subzero_package_dir,
    build_docker_pi_command,
    dockerize_profile,
    ensure_egg_mind_ref_image,
    export_egg_mind_ref,
    force_remove_container,
    prepare_isolated_pi_agent_dir,
    read_subzero_package_version,
    resolve_egg_mind_git_ref,
    resolve_runtime_env,
    resolve_subzero_git_info,
)
from egg_bench.models import AgentProfile, GradeResult, PreparedWorkspace, RunResult, TaskSpec
from egg_bench.reporting import render_ab_markdown
from egg_bench.telemetry import collect_telemetry

_RUN_DIR_LOCK = threading.Lock()
_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_VALID_USER_INPUT_POLICIES = {"auto", "cancel", "tty"}
_VALID_RUNTIMES = {"host", "docker"}
_INTERACTIVE_UI_METHODS = {"select", "confirm", "input", "editor"}

AUTONOMOUS_DIRECTIVE_TEXT = (
    "[Benchmark Mode] This is an unattended automated benchmark run. "
    "Do not ask the user questions or pause for confirmation — make sound engineering "
    "decisions autonomously and keep working until all requirements and verification checks pass."
)

_QUESTION_PAUSE_PATTERNS = (
    re.compile(r"\bwould you like me to\b", re.IGNORECASE),
    re.compile(r"\bshould i (?:proceed|continue|go ahead|implement|fix|run)\b", re.IGNORECASE),
    re.compile(r"\bplease confirm\b", re.IGNORECASE),
    re.compile(r"\blet me know (?:if|how|which|whether)\b", re.IGNORECASE),
    re.compile(r"\bwaiting for your (?:input|confirmation|approval|response)\b", re.IGNORECASE),
    re.compile(r"\bdo you want me to\b", re.IGNORECASE),
    re.compile(r"\bwhich (?:option|approach|one) (?:do you|would you|should)\b", re.IGNORECASE),
)

_PERMANENT_ERROR_PATTERNS = (
    re.compile(r"\binvalid_request_error\b", re.IGNORECASE),
    re.compile(r"\bno model called\b", re.IGNORECASE),
    re.compile(r"\bunknown model\b", re.IGNORECASE),
    re.compile(r"\bmodel\b[^\n]{0,80}\bnot found\b", re.IGNORECASE),
    re.compile(r"\bauthentication_error\b|\binvalid[_\s-]*api[_\s-]*key\b", re.IGNORECASE),
    re.compile(r"\bpermission_denied\b|\bunauthorized\b|\bforbidden\b", re.IGNORECASE),
    re.compile(r"\bcontext_length_exceeded\b|\bmaximum context length\b", re.IGNORECASE),
    re.compile(r"\b(?:http\s*)?(?:400|401|403|404)\b[^\n]{0,120}(?:invalid|bad request|not found|unauthorized|forbidden|no model)", re.IGNORECASE),
)


def resolve_effective_timeout(profile_timeout: int, task_timeout: int) -> int:
    """Combine profile and task wall-clock timeouts (`0` means unlimited)."""
    p = max(0, int(profile_timeout))
    t = max(0, int(task_timeout))
    if p == 0:
        return t
    if t == 0:
        return p
    return min(p, t)


def apply_parallelism_overrides(
    profile: AgentProfile,
    worker_parallel: int | None = None,
    model_parallel_overrides: dict[str, int] | None = None,
    model: str | None = None,
    thinking: str | None = None,
    timeout_sec: int | None = None,
    idle_timeout_sec: int | None = None,
    user_input_policy: str | None = None,
    max_auto_continues: int | None = None,
    exclude_tools: list[str] | None = None,
    runtime: str | None = None,
    docker_image: str | None = None,
    docker_network: str | None = None,
    env_file: str | None = None,
    docker_env: dict[str, str] | None = None,
    egg_mind_ref: str | None = None,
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
        if isinstance(timeout_sec, bool) or int(timeout_sec) < 0:
            raise ValueError(f"timeout_sec must be >= 0 (0 = unlimited), got {timeout_sec!r}")
    if idle_timeout_sec is not None:
        if isinstance(idle_timeout_sec, bool) or int(idle_timeout_sec) < 0:
            raise ValueError(f"idle_timeout_sec must be >= 0 (0 = disabled), got {idle_timeout_sec!r}")
    if user_input_policy is not None:
        norm_policy = user_input_policy.strip().lower()
        if norm_policy not in _VALID_USER_INPUT_POLICIES:
            raise ValueError(
                f"user_input_policy must be one of {sorted(_VALID_USER_INPUT_POLICIES)}, got {user_input_policy!r}"
            )
    if max_auto_continues is not None:
        if isinstance(max_auto_continues, bool) or int(max_auto_continues) < 0:
            raise ValueError(f"max_auto_continues must be >= 0, got {max_auto_continues!r}")
    if runtime is not None:
        norm_rt = runtime.strip().lower()
        if norm_rt not in _VALID_RUNTIMES:
            raise ValueError(
                f"runtime must be one of {sorted(_VALID_RUNTIMES)}, got {runtime!r}"
            )

    updated = copy.deepcopy(profile)
    if model is not None and model.strip():
        updated.model = model.strip()
    if thinking is not None and thinking.strip():
        updated.thinking = thinking.strip()
    if timeout_sec is not None:
        updated.timeout_sec = int(timeout_sec)
    if idle_timeout_sec is not None:
        updated.idle_timeout_sec = int(idle_timeout_sec)
    if worker_parallel is not None:
        updated.worker_parallel = int(worker_parallel)
    if model_parallel_overrides:
        merged = dict(updated.model_parallel or {})
        for k, v in model_parallel_overrides.items():
            merged[str(k)] = int(v)
        updated.model_parallel = merged
    if user_input_policy is not None:
        updated.user_input_policy = user_input_policy.strip().lower()
    if max_auto_continues is not None:
        updated.max_auto_continues = int(max_auto_continues)
    if exclude_tools is not None:
        updated.exclude_tools = [str(t).strip() for t in exclude_tools if str(t).strip()]
    if runtime is not None:
        updated.runtime = runtime.strip().lower()
    if docker_image is not None and docker_image.strip():
        updated.docker_image = docker_image.strip()
    if docker_network is not None and docker_network.strip():
        updated.docker_network = docker_network.strip()
    if env_file is not None and str(env_file).strip():
        updated.env_file = str(env_file).strip()
    if docker_env:
        merged_denv = dict(updated.docker_env or {})
        for k, v in docker_env.items():
            merged_denv[str(k)] = str(v)
        updated.docker_env = merged_denv
    if egg_mind_ref is not None and egg_mind_ref.strip():
        updated.egg_mind_ref = egg_mind_ref.strip()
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
    if profile.exclude_tools:
        patterns = [t.strip() for t in profile.exclude_tools if t and t.strip()]
        if patterns:
            cmd.extend(["--exclude-tools", ",".join(patterns)])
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
    """Join profile prompt_prefix (if non-empty), prepared task prompt, and autonomous directive."""
    parts: list[str] = []
    prefix = (profile.prompt_prefix or "").strip()
    body = (prepared.prompt or task.prompt or "").strip()
    if prefix:
        parts.append(prefix)
    if body:
        parts.append(body)
    if profile.autonomous_directive and profile.user_input_policy != "tty":
        parts.append(AUTONOMOUS_DIRECTIVE_TEXT)
    return "\n\n".join(parts)


def handle_extension_ui_request(
    event: dict[str, object],
    policy: str = "auto",
    tty_input_fn: Callable[[str], str] | None = None,
) -> dict[str, object] | None:
    """Build a Pi RPC `extension_ui_response` for interactive UI requests (`select`/`confirm`/`input`/`editor`).

    Returns `None` for non-interactive fire-and-forget UI events (`notify`, `setStatus`, etc.).
    """
    if event.get("type") != "extension_ui_request":
        return None
    method = str(event.get("method", "")).strip()
    if method not in _INTERACTIVE_UI_METHODS:
        return None
    req_id = str(event.get("id", "")).strip()
    if not req_id:
        return None

    norm_policy = (policy or "auto").strip().lower()
    if norm_policy == "cancel":
        return {"type": "extension_ui_response", "id": req_id, "cancelled": True}

    if norm_policy == "tty":
        reader = tty_input_fn or input
        title = str(event.get("title") or event.get("message") or method)
        try:
            if method == "select":
                options = [str(o) for o in (event.get("options") or [])]
                prompt_text = f"[egg-bench UI select] {title} ({', '.join(options)}): "
                ans = reader(prompt_text).strip()
                if not ans:
                    return {"type": "extension_ui_response", "id": req_id, "cancelled": True}
                return {"type": "extension_ui_response", "id": req_id, "value": ans}
            if method == "confirm":
                ans = reader(f"[egg-bench UI confirm] {title} [y/N]: ").strip().lower()
                return {"type": "extension_ui_response", "id": req_id, "confirmed": ans in {"y", "yes"}}
            ans = reader(f"[egg-bench UI {method}] {title}: ").strip()
            if not ans:
                return {"type": "extension_ui_response", "id": req_id, "cancelled": True}
            return {"type": "extension_ui_response", "id": req_id, "value": ans}
        except (EOFError, OSError):
            return {"type": "extension_ui_response", "id": req_id, "cancelled": True}

    # Default: "auto" unattended benchmark policy
    if method == "select":
        options = [str(o) for o in (event.get("options") or [])]
        if not options:
            return {"type": "extension_ui_response", "id": req_id, "cancelled": True}
        recommended = next((o for o in options if "(recommended)" in o.lower()), options[0])
        return {"type": "extension_ui_response", "id": req_id, "value": recommended}
    if method == "confirm":
        return {"type": "extension_ui_response", "id": req_id, "confirmed": True}
    return {
        "type": "extension_ui_response",
        "id": req_id,
        "value": "Proceed autonomously using your best engineering judgment.",
    }


def _extract_text_from_message(msg: object) -> str:
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = [
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "\n".join(c for c in chunks if c)
    return ""


def is_permanent_api_error(error_text: str) -> bool:
    """Return True for fatal 4xx/config errors (unknown model, bad auth, invalid request) that should never be retried."""
    text = (error_text or "").strip()
    if not text:
        return False
    return any(pat.search(text) for pat in _PERMANENT_ERROR_PATTERNS)


def should_auto_continue(
    stop_reason: str | None,
    last_assistant_text: str,
    policy: str,
    used: int,
    max_continues: int,
    error_message: str = "",
) -> tuple[bool, str, str]:
    """Decide whether an unattended RPC run should auto-continue after `agent_end`.

    Symmetric across all profiles: triggers only on transient API/network errors or
    explicit user-confirmation questions (never leaks test/grading hints), and fails
    fast on permanent HTTP 4xx errors (unknown model, invalid request, auth failure).
    """
    if (policy or "auto").strip().lower() != "auto":
        return False, "", ""
    if max_continues <= 0 or used >= max_continues:
        return False, "", ""

    sr = (stop_reason or "").strip().lower()
    if sr == "error":
        combined_err = "\n".join(part for part in (error_message, last_assistant_text) if part)
        if is_permanent_api_error(combined_err):
            return False, "permanent_error", ""
        return (
            True,
            "transient_error",
            "A transient API or network error interrupted your previous turn. Resume autonomously from where you left off.",
        )

    text = (last_assistant_text or "").strip()
    if not text:
        return False, "", ""

    tail = text[-600:]
    last_nonempty_line = next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), "")
    if last_nonempty_line.endswith("?") or any(pat.search(tail) for pat in _QUESTION_PAUSE_PATTERNS):
        return (
            True,
            "user_question_pause",
            "Continue autonomously using your best engineering judgment until the task is complete and verified. Do not wait for user confirmation.",
        )

    return False, "", ""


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


def _latest_path_mtime(paths: list[Path] | None) -> float:
    """Return the newest modification timestamp (epoch seconds) across any existing files/dirs."""
    latest = 0.0
    for root in (paths or []):
        try:
            if not root.exists():
                continue
            st = root.stat()
            if st.st_mtime > latest:
                latest = st.st_mtime
            if root.is_dir():
                for child in root.rglob("*"):
                    try:
                        cst = child.stat()
                        if cst.st_mtime > latest:
                            latest = cst.st_mtime
                    except OSError:
                        continue
        except OSError:
            continue
    return latest


def run_pi_headless(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int,
    launch_mode: str,
    prompt: str,
    log_path: Path,
    *,
    user_input_policy: str = "auto",
    max_auto_continues: int = 5,
    stats_out: dict[str, object] | None = None,
    container_name: str | None = None,
    idle_timeout_sec: int = 0,
    activity_paths: list[Path] | None = None,
) -> tuple[int, bool, float]:
    """Run Pi headlessly in its own POSIX process group with optional wall-clock and idle timeouts.

    - `timeout_sec <= 0`: unlimited wall-clock time (ideal for slow multi-day local models).
    - `idle_timeout_sec > 0`: aborts if both Pi stdout AND `activity_paths` (session logs,
      subzero worker logs, `.egg-memory`) are completely silent for `idle_timeout_sec` seconds.
    - In `rpc` mode, intercepts `extension_ui_request` events according to `user_input_policy`
      (`auto` | `cancel` | `tty`) and applies bounded, symmetric `max_auto_continues`.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = launch_mode.strip().lower()
    stdin_pipe = subprocess.PIPE if mode == "rpc" else subprocess.DEVNULL

    start_ts = time.monotonic()
    last_output_ts = start_ts
    activity_lock = threading.Lock()
    timed_out = False
    timeout_reason: str | None = None
    agent_end_event = threading.Event()
    stopped_after_agent_end = False
    stdin_lock = threading.Lock()

    ui_requests_handled = 0
    ui_request_log: list[dict[str, object]] = []
    auto_continues_used = 0
    auto_continue_reasons: list[str] = []
    last_stop_reason: str | None = None
    last_assistant_text = ""
    last_error_message = ""
    in_auto_retry = False
    last_auto_continue_inflight = False

    wall_limit = float(timeout_sec) if timeout_sec and timeout_sec > 0 else None
    idle_limit = float(idle_timeout_sec) if idle_timeout_sec and idle_timeout_sec > 0 else None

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

        def _send_rpc(obj: dict[str, object]) -> bool:
            if proc.stdin is None or proc.stdin.closed:
                return False
            data = (json.dumps(obj) + "\n").encode("utf-8")
            with stdin_lock:
                if proc.stdin.closed:
                    return False
                try:
                    proc.stdin.write(data)
                    proc.stdin.flush()
                    return True
                except (BrokenPipeError, OSError):
                    return False

        def _stream_output() -> None:
            nonlocal ui_requests_handled, auto_continues_used, last_stop_reason, last_assistant_text, last_error_message, last_output_ts, in_auto_retry, last_auto_continue_inflight
            assert proc.stdout is not None
            try:
                for raw_line in iter(proc.stdout.readline, b""):
                    with activity_lock:
                        last_output_ts = time.monotonic()
                    log_file.write(raw_line)
                    log_file.flush()
                    if mode != "rpc" or agent_end_event.is_set():
                        continue
                    stripped = raw_line.strip()
                    if not stripped.startswith(b"{"):
                        continue
                    try:
                        event = json.loads(stripped.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue

                    etype = event.get("type")
                    if etype == "auto_retry_start":
                        in_auto_retry = True
                        err_msg = event.get("errorMessage") or event.get("error")
                        if err_msg:
                            last_error_message = str(err_msg)
                    elif etype == "auto_retry_end":
                        in_auto_retry = False
                        if event.get("success") is True:
                            last_stop_reason = None
                            last_error_message = ""
                        else:
                            err_msg = event.get("finalError") or event.get("errorMessage") or event.get("error")
                            if err_msg:
                                last_error_message = str(err_msg)
                            last_stop_reason = "error"
                            do_cont, reason, nudge = should_auto_continue(
                                last_stop_reason,
                                last_assistant_text,
                                policy=user_input_policy,
                                used=auto_continues_used,
                                max_continues=max_auto_continues,
                                error_message=last_error_message,
                            )
                            if do_cont:
                                time.sleep(min(5.0, 0.5 * (auto_continues_used + 1)))
                                if _send_rpc({"type": "prompt", "message": nudge}):
                                    auto_continues_used += 1
                                    auto_continue_reasons.append(reason)
                                    last_auto_continue_inflight = True
                                    last_stop_reason = None
                                    last_assistant_text = ""
                                    last_error_message = ""
                                else:
                                    agent_end_event.set()
                            else:
                                agent_end_event.set()
                    elif etype == "response":
                        if event.get("command") == "prompt" and last_auto_continue_inflight:
                            last_auto_continue_inflight = False
                            err_txt = str(event.get("error") or "")
                            if event.get("success") is False and "already processing" in err_txt.lower():
                                # Pi had already entered its own retry/turn loop; do not burn an auto_continue slot.
                                if auto_continues_used > 0:
                                    auto_continues_used -= 1
                                if auto_continue_reasons:
                                    auto_continue_reasons.pop()
                    elif etype == "extension_ui_request":
                        resp = handle_extension_ui_request(event, policy=user_input_policy)
                        if resp is not None:
                            if _send_rpc(resp):
                                ui_requests_handled += 1
                                ui_request_log.append(
                                    {
                                        "id": event.get("id"),
                                        "method": event.get("method"),
                                        "policy": user_input_policy,
                                        "response": resp,
                                    }
                                )
                    elif etype in {"message_end", "turn_end"}:
                        msg = event.get("message")
                        if isinstance(msg, dict) and msg.get("role") == "assistant":
                            sr = msg.get("stopReason")
                            if sr is not None:
                                last_stop_reason = str(sr)
                            err_msg = msg.get("errorMessage") or msg.get("error")
                            if err_msg:
                                last_error_message = str(err_msg)
                            txt = _extract_text_from_message(msg)
                            if txt:
                                last_assistant_text = txt
                    elif etype == "agent_end":
                        # Also inspect messages array embedded in `agent_end`, if provided
                        msgs = event.get("messages")
                        if isinstance(msgs, list):
                            for m in reversed(msgs):
                                if isinstance(m, dict) and m.get("role") == "assistant":
                                    if m.get("stopReason") is not None:
                                        last_stop_reason = str(m.get("stopReason"))
                                    err_msg = m.get("errorMessage") or m.get("error")
                                    if err_msg:
                                        last_error_message = str(err_msg)
                                    txt = _extract_text_from_message(m)
                                    if txt:
                                        last_assistant_text = txt
                                    break
                        if event.get("stopReason") is not None:
                            last_stop_reason = str(event.get("stopReason"))
                        if event.get("errorMessage") or event.get("error"):
                            last_error_message = str(event.get("errorMessage") or event.get("error"))

                        if in_auto_retry:
                            # Pi is actively running its internal retry backoff; wait for auto_retry_end.
                            continue

                        do_cont, reason, nudge = should_auto_continue(
                            last_stop_reason,
                            last_assistant_text,
                            policy=user_input_policy,
                            used=auto_continues_used,
                            max_continues=max_auto_continues,
                            error_message=last_error_message,
                        )
                        if do_cont:
                            if reason == "transient_error":
                                time.sleep(min(5.0, 0.5 * (auto_continues_used + 1)))
                            if _send_rpc({"type": "prompt", "message": nudge}):
                                auto_continues_used += 1
                                auto_continue_reasons.append(reason)
                                last_auto_continue_inflight = True
                                last_stop_reason = None
                                last_assistant_text = ""
                                last_error_message = ""
                            else:
                                agent_end_event.set()
                        else:
                            agent_end_event.set()
            except ValueError:
                pass

        reader = threading.Thread(target=_stream_output, daemon=True)
        reader.start()

        try:
            if mode == "rpc":
                _send_rpc({"type": "prompt", "message": prompt})

            while True:
                if proc.poll() is not None:
                    break

                now = time.monotonic()
                remaining_wall: float | None = (
                    wall_limit - (now - start_ts) if wall_limit is not None else None
                )
                if remaining_wall is not None and remaining_wall <= 0:
                    timed_out = True
                    timeout_reason = "wall_timeout"
                    _kill_process_group(proc, grace_sec=5.0)
                    if container_name:
                        force_remove_container(container_name)
                    break

                remaining_idle: float | None = None
                if idle_limit is not None:
                    with activity_lock:
                        idle_elapsed = now - last_output_ts
                    if idle_elapsed >= idle_limit:
                        # Double-check worker/session file mtimes so active subzero workers never false-trigger
                        latest_fs = _latest_path_mtime(activity_paths)
                        fs_idle = (time.time() - latest_fs) if latest_fs > 0 else idle_elapsed
                        if fs_idle >= idle_limit:
                            timed_out = True
                            timeout_reason = "idle_timeout"
                            _kill_process_group(proc, grace_sec=5.0)
                            if container_name:
                                force_remove_container(container_name)
                            break
                        with activity_lock:
                            last_output_ts = now - max(0.0, fs_idle)
                        remaining_idle = max(0.05, idle_limit - max(0.0, fs_idle))
                    else:
                        remaining_idle = idle_limit - idle_elapsed

                if mode == "rpc" and agent_end_event.is_set():
                    with stdin_lock:
                        if proc.stdin is not None and not proc.stdin.closed:
                            try:
                                proc.stdin.close()
                            except OSError:
                                pass
                    grace = 5.0 if remaining_wall is None else min(5.0, max(0.5, remaining_wall))
                    try:
                        proc.wait(timeout=grace)
                    except subprocess.TimeoutExpired:
                        stopped_after_agent_end = True
                        _kill_process_group(proc, grace_sec=2.0)
                    break

                candidates = [0.1]
                if remaining_wall is not None:
                    candidates.append(max(0.01, remaining_wall))
                if remaining_idle is not None:
                    candidates.append(max(0.01, remaining_idle))
                step = min(candidates)
                if mode == "rpc":
                    agent_end_event.wait(timeout=step)
                else:
                    try:
                        proc.wait(timeout=step)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            with stdin_lock:
                if proc.stdin is not None and not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
            if proc.poll() is None:
                _kill_process_group(proc, grace_sec=2.0)
                if container_name:
                    force_remove_container(container_name)
            elif timed_out and container_name:
                force_remove_container(container_name)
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

    if stats_out is not None:
        stats_out["ui_requests_handled"] = ui_requests_handled
        stats_out["ui_requests"] = ui_request_log
        stats_out["auto_continues_used"] = auto_continues_used
        stats_out["auto_continue_reasons"] = auto_continue_reasons
        stats_out["timeout_reason"] = timeout_reason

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


def _rewrite_host_profile_for_egg_mind_dir(profile: AgentProfile, exported_egg_dir: Path) -> AgentProfile:
    """Rewire a host-runtime profile's egg-mind extension and skills paths to an exported snapshot."""
    updated = copy.deepcopy(profile)
    new_exts: list[str] = []
    for ext in updated.extensions or []:
        norm = ext.replace("\\", "/")
        if "egg-mind" in norm and norm.endswith("index.mjs"):
            new_exts.append(str((exported_egg_dir / "extensions" / "pi" / "index.mjs").resolve()))
        else:
            new_exts.append(ext)
    updated.extensions = new_exts

    if isinstance(updated.subzero_yaml, dict):
        sz = copy.deepcopy(updated.subzero_yaml)
        skills = sz.get("skills")
        if isinstance(skills, dict):
            rewritten_skills: dict[str, object] = {}
            for k, v in skills.items():
                sv = str(v)
                norm = sv.replace("\\", "/").rstrip("/")
                base = Path(norm).name if "/" in norm else str(k)
                if base.startswith("egg-mind-") or "egg-mind" in norm:
                    rewritten_skills[str(k)] = str((exported_egg_dir / "skills" / base).resolve())
                else:
                    rewritten_skills[str(k)] = v
            sz["skills"] = rewritten_skills
        updated.subzero_yaml = sz
    return updated


def _collect_provenance(profile: AgentProfile, egg_git_info: dict[str, object] | None = None) -> dict[str, object]:
    """Capture git/package provenance for `result.json` (best-effort, never fails a run)."""
    prov: dict[str, object] = {
        "runtime": (profile.runtime or "host").strip().lower(),
        "model": profile.model,
        "thinking": profile.thinking,
    }
    if prov["runtime"] == "docker":
        prov["docker_image"] = profile.docker_image

    vars_map = default_path_vars()
    git_info = egg_git_info
    if git_info is None:
        try:
            git_info = resolve_egg_mind_git_ref(Path(vars_map["EGG_MIND_DIR"]), ref=profile.egg_mind_ref)
        except Exception:
            git_info = None
    if git_info:
        if git_info.get("ref"):
            prov["egg_mind_ref"] = git_info["ref"]
        if git_info.get("sha"):
            prov["egg_mind_sha"] = git_info["sha"]
        if git_info.get("short_sha"):
            prov["egg_mind_short_sha"] = git_info["short_sha"]
        prov["egg_mind_dirty"] = bool(git_info.get("dirty", False))

    try:
        sz_pkg = _locate_subzero_package_dir(vars_map)
        sz_ver = read_subzero_package_version(sz_pkg)
        if sz_ver:
            prov["subzero_version"] = sz_ver
        sz_git = resolve_subzero_git_info(sz_pkg)
        if sz_git.get("ref"):
            prov["subzero_ref"] = sz_git["ref"]
        if sz_git.get("sha"):
            prov["subzero_sha"] = sz_git["sha"]
        if sz_git.get("short_sha"):
            prov["subzero_short_sha"] = sz_git["short_sha"]
        if sz_git.get("sha"):
            prov["subzero_dirty"] = bool(sz_git.get("dirty", False))
    except Exception:
        pass
    return prov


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
    active_profile = copy.deepcopy(profile)
    egg_git_info: dict[str, object] | None = None
    extra_ref_notes: list[str] = []

    if active_profile.egg_mind_ref and active_profile.egg_mind_ref.strip():
        ref_str = active_profile.egg_mind_ref.strip()
        runtime = (active_profile.runtime or "host").strip().lower()
        if runtime == "docker":
            if active_profile.docker_image in {"", DEFAULT_DOCKER_IMAGE}:
                ref_tag, egg_git_info = ensure_egg_mind_ref_image(ref_str, dry_run=dry_run)
                active_profile.docker_image = ref_tag
            else:
                vars_map = default_path_vars()
                egg_git_info = resolve_egg_mind_git_ref(Path(vars_map["EGG_MIND_DIR"]), ref=ref_str)
        else:
            vars_map = default_path_vars()
            egg_dir = Path(vars_map["EGG_MIND_DIR"])
            egg_git_info = resolve_egg_mind_git_ref(egg_dir, ref=ref_str)
            exported_dir = export_egg_mind_ref(egg_dir, str(egg_git_info["sha"]), run_dir / "egg-mind-ref")
            active_profile = _rewrite_host_profile_for_egg_mind_dir(active_profile, exported_dir)
        extra_ref_notes.append(f"egg_mind_ref={ref_str}@{egg_git_info.get('short_sha') or '?'}")

    # Snapshot provenance at launch time (matching the Docker image / checkout actually run)
    provenance = _collect_provenance(active_profile, egg_git_info=egg_git_info)
    prepared = adapter.prepare(task, run_dir, active_profile)

    try:
        full_prompt = compose_prompt(active_profile, task, prepared)
        effective_timeout = resolve_effective_timeout(active_profile.timeout_sec, task.timeout_sec)
        notes: list[str] = list(extra_ref_notes)
        exec_stats: dict[str, object] = {}

        if adapter.supports_host_pi():
            pi_agent_dir = run_dir / "pi-agent"
            runtime = (active_profile.runtime or "host").strip().lower()
            container_name: str | None = None

            if runtime == "docker":
                prepare_isolated_pi_agent_dir(pi_agent_dir, active_profile, runtime="docker")
                docker_profile = dockerize_profile(active_profile)
                write_subzero_config(prepared.workspace_dir, docker_profile)
                runtime_env, forwarded_keys = resolve_runtime_env(
                    active_profile,
                    require_key=not dry_run,
                )
                cmd, env, container_name = build_docker_pi_command(
                    profile=active_profile,
                    task=task,
                    run_id=run_id,
                    workspace_dir=prepared.workspace_dir,
                    session_dir=session_dir,
                    pi_agent_dir=pi_agent_dir,
                    prompt=full_prompt,
                    docker_venv_dir=run_dir / "docker-venv",
                    runtime_env=runtime_env,
                    forwarded_keys=forwarded_keys,
                )
                notes.append(f"runtime=docker ({active_profile.docker_image})")
            else:
                prepare_isolated_pi_agent_dir(pi_agent_dir, active_profile, runtime="host")
                write_subzero_config(prepared.workspace_dir, active_profile)
                cmd = build_pi_command(active_profile, session_dir, full_prompt)
                runtime_env, _ = resolve_runtime_env(active_profile, require_key=False)
                env = dict(os.environ)
                env.update(runtime_env)
                env["PI_CODING_AGENT_DIR"] = str(pi_agent_dir)
                notes.append("runtime=host (isolated pi-agent)")

            if dry_run:
                exit_code, timed_out, wall_sec = 0, False, 0.0
                notes.append("dry_run")
            else:
                activity_paths = [
                    session_dir,
                    prepared.workspace_dir / ".agents" / "subzero" / "sessions",
                    prepared.workspace_dir / ".egg-memory",
                ]
                exit_code, timed_out, wall_sec = run_pi_headless(
                    cmd=cmd,
                    cwd=prepared.workspace_dir,
                    env=env,
                    timeout_sec=effective_timeout,
                    launch_mode=active_profile.launch_mode,
                    prompt=full_prompt,
                    log_path=run_dir / "pi.log",
                    user_input_policy=active_profile.user_input_policy,
                    max_auto_continues=active_profile.max_auto_continues,
                    stats_out=exec_stats,
                    container_name=container_name,
                    idle_timeout_sec=active_profile.idle_timeout_sec,
                    activity_paths=activity_paths,
                )
        else:
            cmd = build_pi_command(active_profile, session_dir, full_prompt)
            exec_info = adapter.execute_agent(
                task,
                prepared,
                active_profile,
                effective_timeout,
                dry_run=dry_run,
            ) or {}
            exit_code = int(exec_info.get("exit_code", 0))
            timed_out = bool(exec_info.get("timed_out", False))
            wall_sec = float(exec_info.get("wall_sec", 0.0))
            if "command" in exec_info and exec_info["command"] is not None:
                cmd = [str(c) for c in exec_info["command"]]
            if "ui_requests_handled" in exec_info:
                exec_stats["ui_requests_handled"] = exec_info["ui_requests_handled"]
            if "auto_continues_used" in exec_info:
                exec_stats["auto_continues_used"] = exec_info["auto_continues_used"]
            if "auto_continue_reasons" in exec_info:
                exec_stats["auto_continue_reasons"] = exec_info["auto_continue_reasons"]
            if "timeout_reason" in exec_info:
                exec_stats["timeout_reason"] = exec_info["timeout_reason"]
            if "notes" in exec_info and exec_info["notes"]:
                notes.extend(str(n) for n in exec_info["notes"])
            if dry_run and "dry_run" not in notes:
                notes.append("dry_run")

        if timed_out:
            t_reason = exec_stats.get("timeout_reason")
            if t_reason == "idle_timeout":
                notes.append(f"idle_timeout={active_profile.idle_timeout_sec}s")
            elif effective_timeout > 0:
                notes.append(f"wall_timeout={effective_timeout}s")

        ui_requests_handled = int(exec_stats.get("ui_requests_handled", 0) or 0)
        auto_continues_used = int(exec_stats.get("auto_continues_used", 0) or 0)
        if ui_requests_handled > 0:
            notes.append(f"ui_requests_handled={ui_requests_handled} (policy={active_profile.user_input_policy})")
        if auto_continues_used > 0:
            reasons = ",".join(str(x) for x in (exec_stats.get("auto_continue_reasons") or []))
            notes.append(f"auto_continues={auto_continues_used} ({reasons})")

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
            egg_mind_bin=active_profile.env.get("EGG_MIND_BIN"),
        )
        finished_at = datetime.now(timezone.utc).isoformat()

        result = RunResult(
            run_id=run_id,
            task_id=task.id,
            suite=task.suite,
            profile=active_profile.name,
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
            ui_requests_handled=ui_requests_handled,
            auto_continues_used=auto_continues_used,
            provenance=provenance,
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
