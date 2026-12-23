"""Tests for runner, subzero config injection, process-group timeouts, batching, reporting, and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time

import pytest
import yaml

from egg_bench.adapters.base import BenchmarkAdapter
from egg_bench.cli import main as cli_main, parse_model_parallel_args
from egg_bench.config import load_profile, repo_root
from egg_bench.models import (
    AgentProfile,
    GradeResult,
    PreparedWorkspace,
    RunResult,
    SessionStats,
    TaskSpec,
    TelemetrySummary,
    TokenUsage,
)
from egg_bench.reporting import (
    compute_run_delta,
    extract_run_model,
    extract_run_thinking,
    find_cached_run,
    find_latest_matching_run,
    find_reference_run,
    load_pinned_baselines,
    load_run_result,
    pin_baseline_run,
    render_ab_markdown,
    render_regression_markdown,
    render_suite_regression_markdown,
    unpin_baseline_run,
    write_comparison_report,
    write_suite_regression_report,
)
from egg_bench.runner import (
    AUTONOMOUS_DIRECTIVE_TEXT,
    apply_parallelism_overrides,
    build_pi_command,
    compose_prompt,
    execute_batch,
    execute_single_run,
    handle_extension_ui_request,
    resolve_effective_timeout,
    run_pi_headless,
    should_auto_continue,
    write_subzero_config,
)


class _DummyAdapter(BenchmarkAdapter):
    suite = "commit0"

    def __init__(self, delay_sec: float = 0.0, fail_grade: bool = False) -> None:
        self.delay_sec = delay_sec
        self.fail_grade = fail_grade
        self.cleaned: list[Path] = []
        self.active_count = 0
        self.max_seen_active = 0
        self._lock = threading.Lock()

    def prepare(self, task: TaskSpec, run_dir: Path, profile: AgentProfile) -> PreparedWorkspace:
        ws = run_dir / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        return PreparedWorkspace(
            task_id=task.id,
            suite=task.suite,
            workspace_dir=ws,
            run_dir=run_dir,
            prompt=task.prompt,
        )

    def supports_host_pi(self) -> bool:
        return False

    def execute_agent(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
        profile: AgentProfile,
        timeout_sec: int,
        dry_run: bool = False,
    ) -> dict:
        with self._lock:
            self.active_count += 1
            self.max_seen_active = max(self.max_seen_active, self.active_count)
        try:
            if self.delay_sec > 0:
                time.sleep(self.delay_sec)
        finally:
            with self._lock:
                self.active_count -= 1
        return {
            "exit_code": 0,
            "timed_out": False,
            "wall_sec": self.delay_sec,
            "command": ["fake-pi", "--profile", profile.name],
        }

    def grade(self, task: TaskSpec, prepared: PreparedWorkspace) -> GradeResult:
        if self.fail_grade:
            raise RuntimeError("boom during grading")
        return GradeResult(
            task_id=task.id,
            suite=task.suite,
            passed=True,
            primary_score=0.95,
            primary_metric_name="pass_rate",
            integrity_ok=True,
            summary=f"graded {task.id}",
        )

    def cleanup(self, prepared: PreparedWorkspace) -> None:
        self.cleaned.append(prepared.workspace_dir)


def test_apply_parallelism_overrides_and_validation() -> None:
    base = load_profile("eggmind", root=repo_root())
    orig_model = base.model
    orig_mp = dict(base.model_parallel)

    updated = apply_parallelism_overrides(
        base,
        worker_parallel=2,
        model_parallel_overrides={"qoherent/custom-fast": 3},
        model="qoherent/new-model",
        thinking="medium",
        timeout_sec=1800,
    )
    # Original profile untouched
    assert base.model == orig_model
    assert base.model_parallel == orig_mp
    assert base.worker_parallel is None

    # Updated profile reflects overrides
    assert updated.model == "qoherent/new-model"
    assert updated.thinking == "medium"
    assert updated.timeout_sec == 1800
    assert updated.worker_parallel == 2
    assert updated.model_parallel["qoherent/custom-fast"] == 3
    assert updated.model_parallel["qoherent/big-moe"] == 1

    with pytest.raises(ValueError, match="worker_parallel"):
        apply_parallelism_overrides(base, worker_parallel=0)

    with pytest.raises(ValueError, match="model_parallel"):
        apply_parallelism_overrides(base, model_parallel_overrides={"m": 0})

    # timeout_sec=0 (unlimited) and idle_timeout_sec>=0 are valid; negatives raise
    unlimited = apply_parallelism_overrides(base, timeout_sec=0, idle_timeout_sec=3600)
    assert unlimited.timeout_sec == 0
    assert unlimited.idle_timeout_sec == 3600

    with pytest.raises(ValueError, match="timeout_sec"):
        apply_parallelism_overrides(base, timeout_sec=-1)

    with pytest.raises(ValueError, match="idle_timeout_sec"):
        apply_parallelism_overrides(base, idle_timeout_sec=-5)

    assert resolve_effective_timeout(0, 0) == 0
    assert resolve_effective_timeout(0, 3600) == 3600
    assert resolve_effective_timeout(7200, 0) == 7200
    assert resolve_effective_timeout(7200, 3600) == 3600


def test_write_subzero_config_caps_worker_parallel_and_merges_model_parallel(tmp_path: Path) -> None:
    # Profile without subzero_yaml returns None
    vanilla = load_profile("vanilla", root=repo_root())
    assert write_subzero_config(tmp_path / "ws_vanilla", vanilla) is None

    # Default eggmind profile preserves per-model concurrency (big=1, flash-next=3)
    eggmind = load_profile("eggmind", root=repo_root())
    ws_default = tmp_path / "ws_default"
    written_default = write_subzero_config(ws_default, eggmind)
    assert written_default == ws_default / ".agents" / "subzero.yaml"
    assert written_default.is_file()
    doc_default = yaml.safe_load(written_default.read_text(encoding="utf-8"))
    assert doc_default["models"]["parallel"] == {
        "qoherent/big-moe": 1,
        "qoherent/qwen3.8-flash-next": 3,
    }
    assert set(doc_default["models"]["tiers"].keys()) == {"small", "medium", "large"}
    # Original subzero_yaml was not mutated with `models.parallel`
    assert "parallel" not in (eggmind.subzero_yaml or {}).get("models", {})

    # Explicit worker_parallel=1 override strictly caps ALL listed models and profile.model
    eggmind_capped = apply_parallelism_overrides(eggmind, worker_parallel=1)
    ws1 = tmp_path / "ws_capped"
    written = write_subzero_config(ws1, eggmind_capped)
    assert written == ws1 / ".agents" / "subzero.yaml"
    doc = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert doc["models"]["parallel"] == {
        "qoherent/big-moe": 1,
        "qoherent/qwen3.8-flash-next": 1,
    }

    # Profile without worker_parallel preserves per-model parallel overrides cleanly
    custom = AgentProfile(
        name="custom",
        description="test",
        model="local/big",
        worker_parallel=None,
        model_parallel={"local/big": 1, "local/fast": 3},
        subzero_yaml={"require_agent": True, "models": {"parallel": {"local/existing": 2}}},
    )
    ws2 = tmp_path / "ws_model_parallel"
    written2 = write_subzero_config(ws2, custom)
    assert written2 is not None
    doc2 = yaml.safe_load(written2.read_text(encoding="utf-8"))
    assert doc2["models"]["parallel"] == {
        "local/existing": 2,
        "local/big": 1,
        "local/fast": 3,
    }


def test_build_pi_command_print_and_rpc_and_compose_prompt(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions"
    print_profile = AgentProfile(
        name="vanilla",
        description="baseline",
        model="qoherent/big-moe",
        thinking="high",
        launch_mode="print",
        no_mcp=True,
        no_extensions=True,
        extensions=[],
        extra_pi_args=["--verbose"],
    )
    cmd_print = build_pi_command(print_profile, session_dir, "Solve X")
    assert cmd_print == [
        "pi",
        "--session-dir",
        str(session_dir),
        "--model",
        "qoherent/big-moe",
        "--thinking",
        "high",
        "--no-mcp",
        "--no-extensions",
        "--exclude-tools",
        "ask_user*",
        "--verbose",
        "-p",
        "--mode",
        "json",
        "--",
        "Solve X",
    ]

    rpc_profile = AgentProfile(
        name="eggmind",
        description="swarm",
        model="qoherent/big-moe",
        thinking="high",
        launch_mode="rpc",
        no_mcp=True,
        no_extensions=False,
        extensions=["/ext/a.mjs", "/ext/b.js"],
        prompt_prefix="Use egg-mind.",
    )
    cmd_rpc = build_pi_command(rpc_profile, session_dir, "Solve X")
    assert cmd_rpc == [
        "pi",
        "--session-dir",
        str(session_dir),
        "--model",
        "qoherent/big-moe",
        "--thinking",
        "high",
        "--no-mcp",
        "-e",
        "/ext/a.mjs",
        "-e",
        "/ext/b.js",
        "--exclude-tools",
        "ask_user*",
        "--mode",
        "rpc",
    ]

    task = TaskSpec(id="commit0/tinydb", suite="commit0", description="", prompt="Implement tinydb.")
    prepared = PreparedWorkspace(
        task_id=task.id,
        suite=task.suite,
        workspace_dir=tmp_path,
        run_dir=tmp_path,
        prompt="Implement tinydb.",
    )
    assert compose_prompt(rpc_profile, task, prepared) == (
        f"Use egg-mind.\n\nImplement tinydb.\n\n{AUTONOMOUS_DIRECTIVE_TEXT}"
    )
    assert compose_prompt(print_profile, task, prepared) == (
        f"Implement tinydb.\n\n{AUTONOMOUS_DIRECTIVE_TEXT}"
    )
    tty_profile = apply_parallelism_overrides(print_profile, user_input_policy="tty")
    assert compose_prompt(tty_profile, task, prepared) == "Implement tinydb."


def test_extension_ui_request_policies_and_auto_continue_rules() -> None:
    # Auto policy picks (Recommended) option on select, confirms confirm, answers input/editor, ignores notify
    sel_ev = {
        "type": "extension_ui_request",
        "id": "req-1",
        "method": "select",
        "title": "Pick mode",
        "options": ["Option A", "(Recommended) Option B"],
    }
    assert handle_extension_ui_request(sel_ev, policy="auto") == {
        "type": "extension_ui_response",
        "id": "req-1",
        "value": "(Recommended) Option B",
    }
    assert handle_extension_ui_request(sel_ev, policy="cancel") == {
        "type": "extension_ui_response",
        "id": "req-1",
        "cancelled": True,
    }
    assert handle_extension_ui_request(sel_ev, policy="tty", tty_input_fn=lambda _: "Option A") == {
        "type": "extension_ui_response",
        "id": "req-1",
        "value": "Option A",
    }

    conf_ev = {"type": "extension_ui_request", "id": "req-2", "method": "confirm", "title": "Proceed?", "message": "ok"}
    assert handle_extension_ui_request(conf_ev, policy="auto") == {
        "type": "extension_ui_response",
        "id": "req-2",
        "confirmed": True,
    }
    assert handle_extension_ui_request(conf_ev, policy="tty", tty_input_fn=lambda _: "n") == {
        "type": "extension_ui_response",
        "id": "req-2",
        "confirmed": False,
    }

    inp_ev = {"type": "extension_ui_request", "id": "req-3", "method": "input", "title": "Enter guidance"}
    resp_inp = handle_extension_ui_request(inp_ev, policy="auto")
    assert resp_inp is not None and resp_inp["id"] == "req-3" and "autonomously" in str(resp_inp["value"])

    # Fire-and-forget notify/setStatus must return None
    assert handle_extension_ui_request({"type": "extension_ui_request", "id": "n1", "method": "notify", "message": "hi"}) is None
    assert handle_extension_ui_request({"type": "extension_ui_request", "id": "s1", "method": "setStatus", "statusKey": "k"}) is None

    # Auto-continue triggers symmetrically on transient errors & confirmation questions, never on clean finish or permanent 4xx
    cont, reason, _ = should_auto_continue("error", "partial", "auto", used=0, max_continues=3, error_message="502 Bad Gateway")
    assert cont is True and reason == "transient_error"
    cont, reason, _ = should_auto_continue(
        "error",
        "",
        "auto",
        used=0,
        max_continues=3,
        error_message='400: {"message":"The gateway has no model called big-long-context","type":"invalid_request_error","code":"400"}',
    )
    assert cont is False and reason == "permanent_error"
    cont, reason, _ = should_auto_continue(
        "error",
        "",
        "auto",
        used=0,
        max_continues=3,
        error_message="401 Unauthorized: invalid_api_key",
    )
    assert cont is False and reason == "permanent_error"
    cont, reason, _ = should_auto_continue("stop", "Finished Phase 1. Would you like me to proceed?", "auto", used=1, max_continues=3)
    assert cont is True and reason == "user_question_pause"
    cont, _, _ = should_auto_continue("stop", "All 180 tests pass and mypy has 0 errors.", "auto", used=0, max_continues=3)
    assert cont is False
    cont, _, _ = should_auto_continue("error", "", "cancel", used=0, max_continues=3)
    assert cont is False
    cont, _, _ = should_auto_continue("error", "", "auto", used=3, max_continues=3)
    assert cont is False


def test_run_pi_headless_rpc_handles_ui_requests_and_auto_continues(tmp_path: Path) -> None:
    script = tmp_path / "fake_pi_interactive_rpc.py"
    transcript_file = tmp_path / "stdin_transcript.jsonl"
    script.write_text(
        "import json, sys\n"
        f"out = {str(transcript_file)!r}\n"
        "def read_msg():\n"
        "    line = sys.stdin.readline()\n"
        "    with open(out, 'a', encoding='utf-8') as f:\n"
        "        f.write(line)\n"
        "    return json.loads(line)\n"
        "# 1. Initial prompt\n"
        "m1 = read_msg()\n"
        "assert m1['type'] == 'prompt'\n"
        "# 2. Emit interactive select UI request and wait for extension_ui_response\n"
        "print(json.dumps({'type': 'extension_ui_request', 'id': 'ui-1', 'method': 'select', 'title': 'Choose', 'options': ['A', '(Recommended) B']}), flush=True)\n"
        "ui_resp = read_msg()\n"
        "assert ui_resp == {'type': 'extension_ui_response', 'id': 'ui-1', 'value': '(Recommended) B'}\n"
        "# 3. Simulate transient error on Turn 1 -> expect auto-continue\n"
        "print(json.dumps({'type': 'agent_end', 'messages': [{'role': 'assistant', 'stopReason': 'error', 'content': [{'type': 'text', 'text': 'ENETUNREACH'}]}]}), flush=True)\n"
        "m2 = read_msg()\n"
        "assert m2['type'] == 'prompt' and 'transient' in m2['message'].lower()\n"
        "# 4. Simulate premature confirmation question on Turn 2 -> expect auto-continue\n"
        "print(json.dumps({'type': 'agent_end', 'messages': [{'role': 'assistant', 'stopReason': 'stop', 'content': [{'type': 'text', 'text': 'Should I proceed with module 2?'}]}]}), flush=True)\n"
        "m3 = read_msg()\n"
        "assert m3['type'] == 'prompt' and 'autonomously' in m3['message'].lower()\n"
        "# 5. Final clean completion -> runner closes stdin\n"
        "print(json.dumps({'type': 'agent_end', 'messages': [{'role': 'assistant', 'stopReason': 'stop', 'content': [{'type': 'text', 'text': 'Done. All tests pass.'}]}]}), flush=True)\n"
        "sys.stdin.read()\n",
        encoding="utf-8",
    )
    stats: dict[str, object] = {}
    rc, timed_out, wall = run_pi_headless(
        cmd=[sys.executable, str(script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=10,
        launch_mode="rpc",
        prompt="Start task",
        log_path=tmp_path / "pi.log",
        user_input_policy="auto",
        max_auto_continues=3,
        stats_out=stats,
    )
    assert rc == 0
    assert timed_out is False
    assert wall < 5.0
    assert stats["ui_requests_handled"] == 1
    assert stats["auto_continues_used"] == 2
    assert stats["auto_continue_reasons"] == ["transient_error", "user_question_pause"]


def test_run_pi_headless_rpc_mode_sends_prompt_and_exits_on_agent_end(tmp_path: Path) -> None:
    script = tmp_path / "fake_pi_rpc.py"
    received_file = tmp_path / "received.json"
    script.write_text(
        "import json, sys, time\n"
        f"out = {str(received_file)!r}\n"
        "line = sys.stdin.readline()\n"
        "with open(out, 'w', encoding='utf-8') as f:\n"
        "    f.write(line)\n"
        "print(json.dumps({'type': 'agent_start'}), flush=True)\n"
        "print(json.dumps({'type': 'agent_end'}), flush=True)\n"
        "# Wait for stdin EOF like a real RPC loop\n"
        "sys.stdin.read()\n",
        encoding="utf-8",
    )
    log_path = tmp_path / "pi.log"
    exit_code, timed_out, wall_sec = run_pi_headless(
        cmd=[sys.executable, str(script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=10,
        launch_mode="rpc",
        prompt="Hello RPC world",
        log_path=log_path,
    )
    assert exit_code == 0
    assert timed_out is False
    assert wall_sec < 5.0
    received = json.loads(received_file.read_text(encoding="utf-8"))
    assert received == {"type": "prompt", "message": "Hello RPC world"}
    assert '"agent_end"' in log_path.read_text(encoding="utf-8")


def test_run_pi_headless_kills_entire_process_group_on_timeout(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    script = tmp_path / "spawner.py"
    script.write_text(
        "import subprocess, sys, time\n"
        f"pid_file = {str(child_pid_file)!r}\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        "with open(pid_file, 'w', encoding='utf-8') as f:\n"
        "    f.write(str(child.pid))\n"
        "print('spawned', child.pid, flush=True)\n"
        "child.wait()\n",
        encoding="utf-8",
    )
    log_path = tmp_path / "timeout.log"
    exit_code, timed_out, wall_sec = run_pi_headless(
        cmd=[sys.executable, str(script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=1,
        launch_mode="print",
        prompt="",
        log_path=log_path,
    )
    assert timed_out is True
    assert exit_code != 0
    assert wall_sec >= 0.9

    # Verify the spawned grandchild `sleep 60` process was also terminated!
    assert child_pid_file.is_file()
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    # Give the kernel a tiny moment to reap the killed grandchild
    alive = True
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, f"Child sleep process {child_pid} survived process-group timeout kill!"


def test_run_pi_headless_unlimited_and_idle_timeout_with_activity(tmp_path: Path) -> None:
    # 1) timeout_sec=0 (unlimited wall clock) completes cleanly
    quick_script = tmp_path / "quick.py"
    quick_script.write_text("print('done', flush=True)\n", encoding="utf-8")
    rc, timed_out, _ = run_pi_headless(
        cmd=[sys.executable, str(quick_script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=0,
        idle_timeout_sec=0,
        launch_mode="print",
        prompt="",
        log_path=tmp_path / "quick.log",
    )
    assert rc == 0
    assert timed_out is False

    # 2) timeout_sec=0 + idle_timeout_sec=1 kills a completely silent hung process
    hang_script = tmp_path / "hang.py"
    hang_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    stats: dict[str, object] = {}
    rc, timed_out, wall_sec = run_pi_headless(
        cmd=[sys.executable, str(hang_script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=0,
        idle_timeout_sec=1,
        launch_mode="print",
        prompt="",
        log_path=tmp_path / "hang.log",
        stats_out=stats,
    )
    assert timed_out is True
    assert rc != 0
    assert stats["timeout_reason"] == "idle_timeout"
    assert wall_sec >= 0.9

    # 3) Active file writes in activity_paths (simulating subzero worker logs) prevent false idle kill
    act_dir = tmp_path / "worker_sessions"
    act_dir.mkdir()
    worker_script = tmp_path / "active_worker.py"
    worker_script.write_text(
        "import pathlib, time\n"
        f"p = pathlib.Path({str(act_dir / 'worker.jsonl')!r})\n"
        "for i in range(6):\n"
        "    p.write_text(f'line {i}\\n', encoding='utf-8')\n"
        "    time.sleep(0.3)\n",
        encoding="utf-8",
    )
    stats_act: dict[str, object] = {}
    rc, timed_out, _ = run_pi_headless(
        cmd=[sys.executable, str(worker_script)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=0,
        idle_timeout_sec=1,
        activity_paths=[act_dir],
        launch_mode="print",
        prompt="",
        log_path=tmp_path / "worker.log",
        stats_out=stats_act,
    )
    assert rc == 0
    assert timed_out is False
    assert stats_act["timeout_reason"] is None


def test_run_pi_headless_rpc_respects_pi_auto_retry_cycle(tmp_path: Path) -> None:
    """Pi's internal auto_retry_start..auto_retry_end loop must not burn egg-bench auto_continues."""
    fake_pi = tmp_path / "fake_pi_retry.py"
    fake_pi.write_text(
        "import json, sys, time\n"
        "line = sys.stdin.readline()\n"
        "# Attempt 1: agent_end error followed immediately by auto_retry_start\n"
        "print(json.dumps({'type': 'agent_end', 'stopReason': 'error', 'errorMessage': 'ECONNREFUSED'}), flush=True)\n"
        "print(json.dumps({'type': 'auto_retry_start', 'attempt': 1, 'maxAttempts': 8, 'errorMessage': 'ECONNREFUSED'}), flush=True)\n"
        "# If egg-bench sent a prompt during attempt 1, reject it as 'already processing'\n"
        "time.sleep(0.1)\n"
        "# Attempts 2..3 while in auto_retry\n"
        "print(json.dumps({'type': 'agent_end', 'stopReason': 'error', 'errorMessage': 'ECONNREFUSED'}), flush=True)\n"
        "print(json.dumps({'type': 'auto_retry_start', 'attempt': 2, 'maxAttempts': 8}), flush=True)\n"
        "print(json.dumps({'type': 'auto_retry_end', 'success': True, 'attempt': 2}), flush=True)\n"
        "# Finally normal completion!\n"
        "print(json.dumps({'type': 'agent_end', 'messages': [{'role': 'assistant', 'stopReason': 'stop', 'content': [{'type': 'text', 'text': 'All done.'}]}]}), flush=True)\n",
        encoding="utf-8",
    )
    stats: dict[str, object] = {}
    rc, timed_out, _ = run_pi_headless(
        cmd=[sys.executable, str(fake_pi)],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=10,
        launch_mode="rpc",
        prompt="start",
        log_path=tmp_path / "retry.log",
        max_auto_continues=2,
        stats_out=stats,
    )
    assert rc == 0
    assert timed_out is False
    # Even with max_auto_continues=2 and 2 error agent_ends during Pi's retry loop, run completed!
    assert int(stats["auto_continues_used"]) <= 1


def test_execute_single_run_and_batch_ordering(tmp_path: Path) -> None:
    task_a = TaskSpec(id="commit0/alpha", suite="commit0", description="", prompt="A")
    task_b = TaskSpec(id="commit0/beta", suite="commit0", description="", prompt="B")
    prof_1 = AgentProfile(name="vanilla", description="")
    prof_2 = AgentProfile(name="eggmind", description="")

    # Dry-run single run writes result.json & report.md and calls cleanup
    dry_adapter = _DummyAdapter()
    dry_res = execute_single_run(task_a, prof_1, tmp_path / "runs_dry", dry_run=True, adapter=dry_adapter)
    assert dry_res.notes == ["dry_run"]
    assert dry_res.grade.primary_metric_name == "dry_run"
    assert (Path(dry_res.run_dir) / "result.json").is_file()
    assert (Path(dry_res.run_dir) / "report.md").is_file()
    assert len(dry_adapter.cleaned) == 1

    # Cleanup runs even if grade raises
    failing_adapter = _DummyAdapter(fail_grade=True)
    with pytest.raises(RuntimeError, match="boom"):
        execute_single_run(task_a, prof_1, tmp_path / "runs_fail", dry_run=False, adapter=failing_adapter)
    assert len(failing_adapter.cleaned) == 1

    # Sequential batch (max_parallel=1) never exceeds 1 concurrent run and preserves order
    seq_adapter = _DummyAdapter(delay_sec=0.05)
    jobs = [(task_a, prof_1), (task_a, prof_2), (task_b, prof_1), (task_b, prof_2)]
    seq_results = execute_batch(
        jobs,
        tmp_path / "runs_seq",
        max_parallel=1,
        adapter_factory=lambda _: seq_adapter,
    )
    assert seq_adapter.max_seen_active == 1
    assert [(r.task_id, r.profile) for r in seq_results] == [
        ("commit0/alpha", "vanilla"),
        ("commit0/alpha", "eggmind"),
        ("commit0/beta", "vanilla"),
        ("commit0/beta", "eggmind"),
    ]

    # Parallel batch (max_parallel=2) runs concurrently AND still preserves exact job order
    par_adapter = _DummyAdapter(delay_sec=0.15)
    par_results = execute_batch(
        jobs,
        tmp_path / "runs_par",
        max_parallel=2,
        adapter_factory=lambda _: par_adapter,
    )
    assert par_adapter.max_seen_active == 2
    assert [(r.task_id, r.profile) for r in par_results] == [
        ("commit0/alpha", "vanilla"),
        ("commit0/alpha", "eggmind"),
        ("commit0/beta", "vanilla"),
        ("commit0/beta", "eggmind"),
    ]


def test_reporting_markdown_and_result_json_round_trip(tmp_path: Path) -> None:
    r1 = RunResult(
        run_id="20261217T100000Z_commit0_tinydb_vanilla",
        task_id="commit0/tinydb",
        suite="commit0",
        profile="vanilla",
        started_at="2026-12-17T10:00:00+00:00",
        finished_at="2026-12-17T10:02:05+00:00",
        wall_sec=125.0,
        exit_code=0,
        timed_out=False,
        workspace_dir=str(tmp_path / "ws1"),
        run_dir=str(tmp_path / "run1"),
        grade=GradeResult(
            task_id="commit0/tinydb",
            suite="commit0",
            passed=False,
            primary_score=0.75,
            primary_metric_name="pass_rate",
            integrity_ok=True,
            summary="150/200 passed",
        ),
        telemetry=TelemetrySummary(
            main=SessionStats(
                session_files=1,
                assistant_turns=12,
                usage=TokenUsage(
                    input_tokens=4000,
                    cache_read_tokens=20000,
                    output_tokens=1500,
                    total_tokens=25500,
                ),
            ),
            grand_total_usage=TokenUsage(
                input_tokens=4000,
                cache_read_tokens=20000,
                output_tokens=1500,
                total_tokens=25500,
            ),
        ),
        command=["pi", "-p", "--mode", "json"],
    )
    r2 = RunResult(
        run_id="20261217T100500Z_commit0_tinydb_eggmind",
        task_id="commit0/tinydb",
        suite="commit0",
        profile="eggmind",
        started_at="2026-12-17T10:05:00+00:00",
        finished_at="2026-12-17T10:08:00+00:00",
        wall_sec=180.0,
        exit_code=0,
        timed_out=False,
        workspace_dir=str(tmp_path / "ws2"),
        run_dir=str(tmp_path / "run2"),
        grade=GradeResult(
            task_id="commit0/tinydb",
            suite="commit0",
            passed=True,
            primary_score=1.0,
            primary_metric_name="pass_rate",
            integrity_ok=True,
            summary="200/200 passed | mypy clean",
        ),
        telemetry=TelemetrySummary(
            main=SessionStats(session_files=1, assistant_turns=6, egg_tool_errors=0),
            workers=SessionStats(session_files=3, assistant_turns=14, egg_tool_errors=1),
            worker_count=3,
            worker_roles={"explorer": 1, "builder": 1, "critic": 1},
            worker_statuses={"completed": 3},
            grand_total_usage=TokenUsage(
                input_tokens=5200,
                cache_read_tokens=31000,
                output_tokens=2800,
                total_tokens=39000,
            ),
            egg_root_status="Verified",
            egg_hazards="0b0000",
            egg_events=18,
        ),
        command=["pi", "--mode", "rpc"],
    )

    md = render_ab_markdown([r1, r2])
    for col in (
        "Profile",
        "Task",
        "Passed",
        "Primary Score",
        "Integrity",
        "Wall Time",
        "Turns",
        "Uncached Input",
        "Cache Read",
        "Output",
        "Grand Total Tokens",
        "Workers",
        "`egg_*` Errors",
        "`egg-mind` Root Status",
        "Summary",
    ):
        assert col in md
    assert "| vanilla |" in md
    assert "| eggmind |" in md
    assert "39,000" in md
    assert "6 (+14w)" in md
    assert "Verified (0b0000)" in md
    assert "200/200 passed \\| mypy clean" in md

    md_path, json_path = write_comparison_report([r1, r2], tmp_path / "report_out")
    assert md_path.is_file()
    assert json_path.is_file()
    comp_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert comp_json["count"] == 2
    assert len(comp_json["runs"]) == 2

    # Round-trip load_run_result from run directory and explicit result.json
    run2_dir = tmp_path / "saved_run2"
    run2_dir.mkdir()
    res_json_path = run2_dir / "result.json"
    res_json_path.write_text(json.dumps(r2.to_dict(), indent=2), encoding="utf-8")

    loaded_from_dir = load_run_result(run2_dir)
    loaded_from_file = load_run_result(res_json_path)
    assert loaded_from_dir == r2
    assert loaded_from_file == r2


def test_cli_helpers_and_list_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert parse_model_parallel_args(["m1=1", "org/m2=3"]) == {"m1": 1, "org/m2": 3}
    with pytest.raises(ValueError):
        parse_model_parallel_args(["badformat"])
    with pytest.raises(ValueError):
        parse_model_parallel_args(["m1=0"])

    rc = cli_main(["list", "--suite", "commit0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "vanilla" in out
    assert "commit0/tinydb" in out

    # CLI report subcommand
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    sample = RunResult(
        run_id="r1",
        task_id="commit0/tinydb",
        suite="commit0",
        profile="vanilla",
        started_at="2026-12-17T00:00:00Z",
        finished_at="2026-12-17T00:00:10Z",
        wall_sec=10.0,
        exit_code=0,
        timed_out=False,
        workspace_dir=str(tmp_path),
        run_dir=str(run_dir),
        grade=GradeResult(
            task_id="commit0/tinydb",
            suite="commit0",
            passed=True,
            primary_score=1.0,
            primary_metric_name="pass_rate",
            summary="all good",
        ),
        telemetry=TelemetrySummary(),
    )
    (run_dir / "result.json").write_text(json.dumps(sample.to_dict()), encoding="utf-8")
    out_md = tmp_path / "summary.md"
    rc_rep = cli_main(["report", str(run_dir), "--out", str(out_md)])
    assert rc_rep == 0
    assert out_md.is_file()
    assert "commit0/tinydb" in out_md.read_text(encoding="utf-8")


def test_cli_import_tb_and_import_mle_delegation(tmp_path: Path) -> None:
    # Minimal Terminal-Bench task dir
    tb_src = tmp_path / "tb_sample"
    (tb_src / "tests").mkdir(parents=True)
    (tb_src / "Dockerfile").write_text("FROM python:3.12-slim\nWORKDIR /app\n", encoding="utf-8")
    (tb_src / "task.yaml").write_text(
        yaml.safe_dump({"instruction": "Print hello world to /app/out.txt", "max_agent_timeout_sec": 600}),
        encoding="utf-8",
    )
    (tb_src / "tests" / "run-tests.sh").write_text("#!/bin/sh\ntest -f /app/out.txt\n", encoding="utf-8")
    tb_out = tmp_path / "out_tb.yaml"
    assert cli_main(["import-tb", str(tb_src), "--id", "hello-tb", "--out", str(tb_out)]) == 0
    assert tb_out.is_file()
    tb_doc = yaml.safe_load(tb_out.read_text(encoding="utf-8"))
    assert tb_doc["id"] == "terminal_bench/hello-tb"
    assert tb_doc["suite"] == "terminal_bench"

    # Minimal MLE-bench data dir
    mle_src = tmp_path / "mle_sample"
    (mle_src / "public").mkdir(parents=True)
    (mle_src / "private").mkdir(parents=True)
    (mle_src / "public" / "sample_submission.csv").write_text("id,target\n1,0\n2,1\n", encoding="utf-8")
    (mle_src / "private" / "test_labels.csv").write_text("id,target\n1,0\n2,1\n", encoding="utf-8")
    mle_out = tmp_path / "out_mle.yaml"
    assert (
        cli_main(
            [
                "import-mle",
                str(mle_src),
                "--id",
                "toy-comp",
                "--metric",
                "accuracy",
                "--direction",
                "max",
                "--bronze",
                "0.75",
                "--silver",
                "0.85",
                "--gold",
                "0.95",
                "--out",
                str(mle_out),
            ]
        )
        == 0
    )
    assert mle_out.is_file()
    mle_doc = yaml.safe_load(mle_out.read_text(encoding="utf-8"))
    assert mle_doc["id"] == "mle_bench/toy-comp"
    assert mle_doc["metric"] == "accuracy"
    assert mle_doc["medals"] == {"bronze": 0.75, "silver": 0.85, "gold": 0.95}


def test_regression_comparison_latest_lookup_and_cli_compare(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _make_run(
        run_id: str,
        started_at: str,
        *,
        passed: bool = True,
        score: float = 1.0,
        wall_sec: float = 1000.0,
        tokens: int = 20_000_000,
        mypy_errors: int = 0,
        egg_status: str = "**Done** (`(Done)`)",
        egg_hazards: str = "0b000000",
        ref: str = "main",
    ) -> RunResult:
        rdir = tmp_path / "runs" / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        res = RunResult(
            run_id=run_id,
            task_id="commit0/tinydb",
            suite="commit0",
            profile="eggmind-spec",
            started_at=started_at,
            finished_at=started_at,
            wall_sec=wall_sec,
            exit_code=0,
            timed_out=False,
            workspace_dir=str(rdir / "workspace"),
            run_dir=str(rdir),
            grade=GradeResult(
                task_id="commit0/tinydb",
                suite="commit0",
                passed=passed,
                primary_score=score,
                primary_metric_name="pytest_pass_rate",
                integrity_ok=True,
                metrics={"mypy_errors": mypy_errors},
                summary="ok",
            ),
            telemetry=TelemetrySummary(
                main=SessionStats(assistant_turns=50),
                workers=SessionStats(assistant_turns=150),
                worker_count=8,
                grand_total_usage=TokenUsage(total_tokens=tokens),
                egg_root_status=egg_status,
                egg_hazards=egg_hazards,
            ),
            provenance={"egg_mind_ref": ref, "egg_mind_short_sha": "abc1234", "subzero_version": "0.2.0-preview.3"},
        )
        (rdir / "result.json").write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
        return res

    base = _make_run("20261219T090000Z_commit0_tinydb_eggmind-spec", "2026-12-19T09:00:00Z", wall_sec=8000.0, tokens=28_000_000, ref="main")
    faster = _make_run("20261219T120000Z_commit0_tinydb_eggmind-spec", "2026-12-19T12:00:00Z", wall_sec=3200.0, tokens=11_000_000, ref="feat/lean")
    broken = _make_run("20261219T130000Z_commit0_tinydb_eggmind-spec", "2026-12-19T13:00:00Z", passed=False, score=0.85, mypy_errors=3, egg_status="Pending", ref="feat/broken")

    # Latest matching lookup finds the newest non-dry-run result
    latest = find_latest_matching_run(tmp_path / "runs", task_id="commit0/tinydb", profile="eggmind-spec")
    assert latest == Path(broken.run_dir)
    latest_excl = find_latest_matching_run(
        tmp_path / "runs",
        task_id="commit0/tinydb",
        profile="eggmind-spec",
        exclude_run_id=broken.run_id,
    )
    assert latest_excl == Path(faster.run_dir)

    # Improved run: no regression, exit 0 with --fail-on-regression
    delta_ok = compute_run_delta(base, faster)
    assert delta_ok["regressed"] is False
    assert delta_ok["verdict"] == "PASS (improved)"
    assert delta_ok["wall_sec"]["pct"] == "-60.0%"
    md_ok = render_regression_markdown(base, faster)
    assert "PASS (improved)" in md_ok
    assert "feat/lean@abc1234" in md_ok

    rc_ok = cli_main(["compare", base.run_dir, faster.run_dir, "--fail-on-regression"])
    assert rc_ok == 0
    assert "PASS (improved)" in capsys.readouterr().out

    # Regressed run: detects pass/score/mypy/egg-mind regressions and returns exit code 2
    delta_bad = compute_run_delta(base, broken)
    assert delta_bad["regressed"] is True
    assert delta_bad["verdict"] == "REGRESSION"
    assert any("pass status" in r for r in delta_bad["regressions"])
    assert any("mypy_errors" in r for r in delta_bad["regressions"])
    assert any("egg-mind root status" in r for r in delta_bad["regressions"])

    rc_bad = cli_main(["compare", base.run_dir, broken.run_dir, "--fail-on-regression"])
    assert rc_bad == 2
    assert "REGRESSION" in capsys.readouterr().out

    # Unified suite regression report renders multi-task summary + catches regressions cleanly
    md_suite = render_suite_regression_markdown("regression", [(faster, base)])
    assert "ALL PASS" in md_suite
    assert "PASS (improved)" in md_suite
    s_md, s_json, any_reg = write_suite_regression_report(
        "regression",
        [(faster, base), (broken, base)],
        tmp_path / "suite_out",
    )
    assert s_md.is_file() and s_json.is_file()
    assert any_reg is True
    assert "REGRESSION / ERRORS" in s_md.read_text(encoding="utf-8")


def test_pinned_baselines_cached_reuse_and_suite_reference_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs_root = tmp_path / "runs"

    def _save_run(
        run_id: str,
        *,
        task_id: str = "terminal_bench/make-mips-interpreter",
        profile: str = "vanilla",
        started_at: str = "2026-12-21T07:01:08Z",
        passed: bool = True,
        score: float = 1.0,
        wall_sec: float = 7376.0,
        tokens: int = 45_000_000,
        model: str = "qoherent/big-moe",
        thinking: str = "high",
        use_legacy_cmd_only: bool = False,
    ) -> RunResult:
        rdir = runs_root / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        prov: dict[str, object] = {} if use_legacy_cmd_only else {"model": model, "thinking": thinking}
        cmd = ["pi", "--model", model, "--thinking", thinking, "--mode", "rpc"]
        res = RunResult(
            run_id=run_id,
            task_id=task_id,
            suite=task_id.split("/", 1)[0],
            profile=profile,
            started_at=started_at,
            finished_at=started_at,
            wall_sec=wall_sec,
            exit_code=0 if passed else 1,
            timed_out=not passed,
            workspace_dir=str(rdir / "workspace"),
            run_dir=str(rdir),
            grade=GradeResult(
                task_id=task_id,
                suite=task_id.split("/", 1)[0],
                passed=passed,
                primary_score=score,
                primary_metric_name="reward",
                integrity_ok=True,
                summary="3/3 passed" if passed else "timeout",
            ),
            telemetry=TelemetrySummary(
                main=SessionStats(assistant_turns=40),
                grand_total_usage=TokenUsage(total_tokens=tokens),
            ),
            command=cmd,
            provenance=prov,
        )
        (rdir / "result.json").write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
        return res

    # Legacy command-only vanilla run (old model) vs current big-moe passing run vs newer failed run
    van_old = _save_run(
        "20261219T090000Z_commit0_tinydb_vanilla",
        task_id="commit0/tinydb",
        model="qoherent/big-long-context",
        wall_sec=772.0,
        tokens=2_300_000,
        use_legacy_cmd_only=True,
    )
    van_mips_pass = _save_run(
        "20261221T070108Z_terminal_bench_make-mips-interpreter_vanilla",
        started_at="2026-12-21T07:01:08Z",
        passed=True,
        score=1.0,
        wall_sec=7376.0,
        tokens=45_331_535,
        model="qoherent/big-moe",
    )
    _save_run(
        "20261221T231219Z_terminal_bench_make-mips-interpreter_vanilla",
        started_at="2026-12-21T23:12:19Z",
        passed=False,
        score=0.0,
        wall_sec=5151.0,
        tokens=23_993_473,
        model="qoherent/big-moe",
    )
    egg_mips_base = _save_run(
        "20261222T053519Z_terminal_bench_make-mips-interpreter_eggmind-spec",
        profile="eggmind-spec",
        started_at="2026-12-22T05:35:19Z",
        passed=True,
        score=1.0,
        wall_sec=17814.0,
        tokens=108_620_000,
        model="qoherent/big-moe",
    )

    assert extract_run_model(van_old) == "qoherent/big-long-context"
    assert extract_run_thinking(van_old) == "high"
    assert extract_run_model(van_mips_pass) == "qoherent/big-moe"

    # Cached reuse ignores the newer failed run and picks the passing big-moe run
    cached_dir, src = find_cached_run(
        runs_root,
        task_id="terminal_bench/make-mips-interpreter",
        profile="vanilla",
        model="qoherent/big-moe",
        thinking="high",
    )
    assert cached_dir == Path(van_mips_pass.run_dir)
    assert src == "cached"

    # Model change invalidates cached reuse (forces fresh vanilla run on new model)
    miss_dir, miss_src = find_cached_run(
        runs_root,
        task_id="commit0/tinydb",
        profile="vanilla",
        model="qoherent/big-moe",
        thinking="high",
    )
    assert miss_dir is None
    assert miss_src == ""

    # Read-only reference lookup still finds the old passing vanilla run for tinydb (with model label)
    ref_tinydb, ref_src = find_reference_run(
        runs_root,
        task_id="commit0/tinydb",
        profile="vanilla",
        preferred_model="qoherent/big-moe",
    )
    assert ref_tinydb == Path(van_old.run_dir)
    assert ref_src == "cached"

    # CLI pin / list / unpin workflow
    assert cli_main(["pin", van_mips_pass.run_dir, "--runs-dir", str(runs_root)]) == 0
    assert "Pinned terminal_bench/make-mips-interpreter (vanilla)" in capsys.readouterr().out
    assert load_pinned_baselines(runs_root) == {
        "terminal_bench/make-mips-interpreter": {"vanilla": van_mips_pass.run_id}
    }
    assert cli_main(["pin", "--list", "--runs-dir", str(runs_root)]) == 0
    assert van_mips_pass.run_id in capsys.readouterr().out

    pinned_dir, pinned_src = find_cached_run(
        runs_root,
        task_id="terminal_bench/make-mips-interpreter",
        profile="vanilla",
        model="qoherent/big-moe",
        thinking="high",
    )
    assert pinned_dir == Path(van_mips_pass.run_dir)
    assert pinned_src == "pinned"

    # End-to-end `suite full-ab`: reuses cached vanilla without executing it, runs only eggmind-spec
    executed_calls: list[tuple[str, str]] = []

    def _fake_execute_single(task, profile, runs_root_arg, dry_run=False):
        executed_calls.append((task.id, profile.name))
        return _save_run(
            f"20261222T150000Z_{task.id.replace('/', '_')}_{profile.name}",
            task_id=task.id,
            profile=profile.name,
            started_at="2026-12-22T15:00:00Z",
            passed=True,
            score=1.0,
            wall_sec=11000.0,
            tokens=65_000_000,
            model=profile.model,
            thinking=profile.thinking,
        )

    import egg_bench.cli as cli_mod

    monkeypatch.setattr(cli_mod, "execute_single_run", _fake_execute_single)
    rc_suite = cli_main(
        [
            "suite",
            "full-ab",
            "--tasks",
            "terminal_bench/make-mips-interpreter",
            "--runs-dir",
            str(runs_root),
        ]
    )
    assert rc_suite == 0
    # Only eggmind-spec ran; vanilla was reused from pinned cache!
    assert executed_calls == [("terminal_bench/make-mips-interpreter", "eggmind-spec")]
    out_suite = capsys.readouterr().out
    assert "vanilla [cached]" in out_suite
    assert "Comparison vs Reference (`vanilla`, cached / zero re-runs)" in out_suite
    assert "20261221T070108Z" in out_suite

    # With --no-cache, vanilla IS executed fresh
    executed_calls.clear()
    rc_nocache = cli_main(
        [
            "suite",
            "full-ab",
            "--tasks",
            "terminal_bench/make-mips-interpreter",
            "--no-cache",
            "--runs-dir",
            str(runs_root),
        ]
    )
    assert rc_nocache == 0
    assert executed_calls == [
        ("terminal_bench/make-mips-interpreter", "vanilla"),
        ("terminal_bench/make-mips-interpreter", "eggmind-spec"),
    ]

    # End-to-end `ab --reuse-vanilla`: only executes eggmind-spec
    batch_calls: list[tuple[str, str]] = []

    def _fake_execute_batch(jobs, runs_root, max_parallel=1, dry_run=False):
        out = []
        for task, profile in jobs:
            batch_calls.append((task.id, profile.name))
            out.append(egg_mips_base)
        return out

    monkeypatch.setattr(cli_mod, "execute_batch", _fake_execute_batch)
    rc_ab = cli_main(
        [
            "ab",
            "--task",
            "terminal_bench/make-mips-interpreter",
            "--profiles",
            "vanilla",
            "eggmind-spec",
            "--reuse-vanilla",
            "--runs-dir",
            str(runs_root),
        ]
    )
    assert rc_ab == 0
    assert batch_calls == [("terminal_bench/make-mips-interpreter", "eggmind-spec")]

    # Unpin cleans up baselines.yaml
    assert cli_main(
        [
            "pin",
            "--unpin",
            "terminal_bench/make-mips-interpreter",
            "vanilla",
            "--runs-dir",
            str(runs_root),
        ]
    ) == 0
    assert load_pinned_baselines(runs_root) == {}
    assert unpin_baseline_run(runs_root, "terminal_bench/make-mips-interpreter", "vanilla") is False


