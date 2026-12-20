"""Tests for Pi session, subzero worker, and egg-mind telemetry collection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat

import pytest

from egg_bench.telemetry import collect_telemetry, parse_pi_session_jsonl


def _write_jsonl(path: Path, lines: list[str | dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = [
        line if isinstance(line, str) else json.dumps(line)
        for line in lines
    ]
    path.write_text("\n".join(rendered) + "\n", encoding="utf-8")


def test_parse_pi_session_jsonl_realistic_and_malformed(tmp_path: Path) -> None:
    session_file = tmp_path / "main.jsonl"
    _write_jsonl(
        session_file,
        [
            {"type": "session", "id": "sess-1", "timestamp": "2026-12-17T10:00:00.000Z"},
            "THIS IS NOT VALID JSON {{{",
            "",
            {
                "type": "message",
                "timestamp": "2026-12-17T10:00:02.000Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "Solve task"}]},
            },
            {
                "type": "message",
                "timestamp": "2026-12-17T10:00:10.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "toolCall", "id": "c1", "name": "egg_init", "arguments": {}},
                        {"type": "toolCall", "id": "c2", "name": "bash", "arguments": {"command": "ls"}},
                    ],
                    "usage": {
                        "input": 1200,
                        "cacheRead": 8000,
                        "cacheWrite": 400,
                        "output": 300,
                        "totalTokens": 9900,
                        "cost": {"total": 0.042},
                    },
                },
            },
            {
                "type": "message",
                "timestamp": "2026-12-17T10:00:12.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "c1",
                    "toolName": "egg_init",
                    "isError": False,
                },
            },
            {
                "type": "message",
                "timestamp": "2026-12-17T10:00:14.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "c2",
                    "toolName": "bash",
                    "isError": True,
                },
            },
            {"type": "compaction", "timestamp": "2026-12-17T10:00:30.000Z", "summary": "compacted"},
            {
                "type": "message",
                "timestamp": "2026-12-17T10:01:00.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "toolCall", "id": "c3", "name": "egg_verify", "arguments": {}},
                    ],
                    "usage": {
                        "input": 500,
                        "cacheRead": 2000,
                        "cacheWrite": 0,
                        "output": 150,
                        "totalTokens": 2650,
                        "cost": {"total": 0.018},
                    },
                },
            },
            {
                "type": "message",
                "timestamp": "2026-12-17T10:01:05.000Z",
                "message": {
                    "role": "toolResult",
                    # No toolName; resolved via toolCallId -> egg_verify!
                    "toolCallId": "c3",
                    "isError": True,
                },
            },
        ],
    )

    stats = parse_pi_session_jsonl(session_file)
    assert stats.session_files == 1
    assert stats.user_turns == 1
    assert stats.assistant_turns == 2
    assert stats.compactions == 1
    assert stats.tool_calls == 3
    assert stats.tool_errors == 2
    assert stats.egg_tool_calls == 2
    assert stats.egg_tool_errors == 1
    assert pytest.approx(stats.wall_sec, abs=1e-3) == 65.0
    assert stats.usage.input_tokens == 1700
    assert stats.usage.cache_read_tokens == 10000
    assert stats.usage.cache_write_tokens == 400
    assert stats.usage.output_tokens == 450
    assert stats.usage.total_tokens == 12550
    assert pytest.approx(stats.usage.cost_usd, rel=1e-6) == 0.06


def test_collect_telemetry_sums_main_workers_and_egg_mind(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions"
    workspace_dir = tmp_path / "workspace"

    # Main Pi session
    _write_jsonl(
        session_dir / "coord.jsonl",
        [
            {
                "type": "message",
                "timestamp": 1765965600000,
                "message": {"role": "user", "content": []},
            },
            {
                "type": "message",
                "timestamp": 1765965620000,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "toolCall", "id": "m1", "name": "egg_plan_workflow"}],
                    "usage": {
                        "input": 1000,
                        "cacheRead": 5000,
                        "cacheWrite": 200,
                        "output": 400,
                        "totalTokens": 6600,
                        "cost": {"total": 0.05},
                    },
                },
            },
        ],
    )

    # Subzero worker sessions
    subzero_sessions = workspace_dir / ".agents" / "subzero" / "sessions"
    _write_jsonl(
        subzero_sessions / "worker_explorer.jsonl",
        [
            {
                "type": "message",
                "timestamp": "2026-12-17T10:00:00Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "toolCall", "id": "w1", "name": "egg_submit"}],
                    "usage": {
                        "input": 300,
                        "cacheRead": 1000,
                        "cacheWrite": 50,
                        "output": 100,
                        "totalTokens": 1450,
                        "cost": {"total": 0.01},
                    },
                },
            },
            {
                "type": "message",
                "timestamp": "2026-12-17T10:00:15Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "w1",
                    "toolName": "egg_submit",
                    "isError": True,
                },
            },
        ],
    )
    _write_jsonl(
        subzero_sessions / "worker_builder.jsonl",
        [
            {"type": "compaction", "timestamp": "2026-12-17T10:01:00Z"},
            {
                "type": "message",
                "timestamp": "2026-12-17T10:01:30Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "toolCall", "id": "w2", "name": "edit"}],
                    "usage": {
                        "input": 700,
                        "cacheRead": 3000,
                        "cacheWrite": 150,
                        "output": 500,
                        "totalTokens": 4350,
                        "cost": {"total": 0.03},
                    },
                },
            },
        ],
    )

    # Subzero index.jsonl (with status update for same worker id)
    _write_jsonl(
        workspace_dir / ".agents" / "subzero" / "index.jsonl",
        [
            {"id": "w-exp-1", "agent": "explorer", "status": "running"},
            {"id": "w-exp-1", "agent": "explorer", "status": "completed"},
            {"id": "w-bld-1", "agent": "builder", "status": "completed"},
            {"id": "w-crt-1", "agent": "critic", "status": "failed"},
        ],
    )

    # egg-mind state.jsonl + fake egg_mind CLI binary
    _write_jsonl(
        workspace_dir / ".egg-memory" / "state.jsonl",
        [
            {"event": "init"},
            {"event": "plan"},
            {"event": "submit"},
            {"event": "verify"},
        ],
    )
    fake_bin = tmp_path / "fake_egg_mind"
    fake_bin.write_text(
        "#!/bin/sh\n"
        "echo 'Root status: Verified (3/3)'\n"
        "echo 'State summary | hazards=0b0101'\n",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    summary = collect_telemetry(session_dir, workspace_dir, egg_mind_bin=str(fake_bin))

    # Main stats
    assert summary.main.session_files == 1
    assert summary.main.assistant_turns == 1
    assert summary.main.wall_sec == pytest.approx(20.0, abs=1e-3)
    assert summary.main.usage.total_tokens == 6600

    # Worker stats
    assert summary.workers.session_files == 2
    assert summary.workers.assistant_turns == 2
    assert summary.workers.compactions == 1
    assert summary.workers.egg_tool_calls == 1
    assert summary.workers.egg_tool_errors == 1
    assert summary.workers.usage.input_tokens == 1000
    assert summary.workers.usage.cache_read_tokens == 4000
    assert summary.workers.usage.output_tokens == 600
    assert summary.workers.usage.total_tokens == 5800

    # Subzero index
    assert summary.worker_count == 3
    assert summary.worker_roles == {"explorer": 1, "builder": 1, "critic": 1}
    assert summary.worker_statuses == {"completed": 2, "failed": 1}

    # Grand total = main + workers
    assert summary.grand_total_usage.input_tokens == 2000
    assert summary.grand_total_usage.cache_read_tokens == 9000
    assert summary.grand_total_usage.cache_write_tokens == 400
    assert summary.grand_total_usage.output_tokens == 1000
    assert summary.grand_total_usage.total_tokens == 12400
    assert summary.grand_total_usage.cost_usd == pytest.approx(0.09, rel=1e-6)

    # egg-mind
    assert summary.egg_events == 4
    assert summary.egg_root_status == "Verified (3/3)"
    assert summary.egg_hazards == "0b0101"


def test_collect_telemetry_handles_missing_paths(tmp_path: Path) -> None:
    summary = collect_telemetry(tmp_path / "missing_sessions", tmp_path / "missing_ws")
    assert summary.main.session_files == 0
    assert summary.workers.session_files == 0
    assert summary.grand_total_usage.total_tokens == 0
    assert summary.egg_events == 0
    assert summary.egg_root_status is None


def test_collect_telemetry_deduplicates_subzero_task_id_rows(tmp_path: Path) -> None:
    """Append-only Subzero index.jsonl rows using `taskId` must deduplicate to latest status."""
    workspace_dir = tmp_path / "workspace"
    _write_jsonl(
        workspace_dir / ".agents" / "subzero" / "index.jsonl",
        [
            {
                "taskId": "sz-exp1",
                "agent": "explorer",
                "status": "running",
                "model": "qoherent/qwen3.8-flash-next",
            },
            {
                "taskId": "sz-bld1",
                "agent": "builder",
                "status": "running",
                "model": "qoherent/qwen3.8-flash-next",
            },
            {
                "taskId": "sz-exp1",
                "agent": "explorer",
                "status": "completed",
                "sessionFile": "/workspace/.agents/subzero/sessions/sz-exp1.jsonl",
            },
            {
                "taskId": "sz-bld1",
                # Terminal row omitting `agent` (or setting None) must preserve spawn metadata
                "agent": None,
                "status": "failed",
            },
            {
                "task_id": "sz-crt1",
                "agent": "critic",
                "status": "running",
            },
            {
                "task_id": "sz-crt1",
                "agent": "critic",
                "status": "completed",
            },
        ],
    )

    summary = collect_telemetry(None, workspace_dir)
    assert summary.worker_count == 3
    assert summary.worker_roles == {"explorer": 1, "builder": 1, "critic": 1}
    assert summary.worker_statuses == {"completed": 2, "failed": 1}
