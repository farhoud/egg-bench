"""Unified telemetry parser for Pi sessions, subzero workers, and egg-mind state."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from egg_bench.config import default_path_vars
from egg_bench.models import SessionStats, TelemetrySummary, TokenUsage


def resolve_default_egg_mind_bin() -> Path:
    """Resolve the default `egg_mind` binary portably via env, PATH, or sibling checkout."""
    return Path(default_path_vars()["EGG_MIND_BIN"])

_ROOT_STATUS_RE = re.compile(r"Root\s+status\s*[:=]\s*([^\n\r|]+)", re.IGNORECASE)
_HAZARDS_BIN_RE = re.compile(r"hazards\s*=\s*(0b[01_]+)", re.IGNORECASE)
_HAZARDS_ANY_RE = re.compile(r"hazards\s*=\s*([^\s,;)|]+)", re.IGNORECASE)


def _to_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        return 0
    try:
        return int(val)
    except (TypeError, ValueError):
        return 0


def _to_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _parse_timestamp_sec(val: Any) -> float | None:
    """Convert ISO-8601 string or epoch seconds/milliseconds to float seconds."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        if num <= 0:
            return None
        # Epoch milliseconds heuristic (> year 5138 in seconds, or > 1e11)
        if num > 1e11:
            return num / 1000.0
        return num
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            try:
                return _parse_timestamp_sec(float(text))
            except ValueError:
                return None
    return None


def _extract_usage(usage_raw: Any) -> TokenUsage:
    """Extract normalized TokenUsage from a Pi assistant message usage dict."""
    if not isinstance(usage_raw, dict):
        return TokenUsage()

    input_tokens = _to_int(
        usage_raw.get("input")
        if usage_raw.get("input") is not None
        else usage_raw.get("input_tokens", usage_raw.get("inputTokens"))
    )
    cache_read = _to_int(
        usage_raw.get("cacheRead")
        if usage_raw.get("cacheRead") is not None
        else usage_raw.get("cache_read_tokens", usage_raw.get("cache_read"))
    )
    cache_write = _to_int(
        usage_raw.get("cacheWrite")
        if usage_raw.get("cacheWrite") is not None
        else usage_raw.get("cache_write_tokens", usage_raw.get("cache_write"))
    )
    output_tokens = _to_int(
        usage_raw.get("output")
        if usage_raw.get("output") is not None
        else usage_raw.get("output_tokens", usage_raw.get("outputTokens"))
    )
    total_tokens = _to_int(
        usage_raw.get("totalTokens")
        if usage_raw.get("totalTokens") is not None
        else usage_raw.get("total_tokens", usage_raw.get("total"))
    )
    if total_tokens == 0 and (input_tokens or cache_read or cache_write or output_tokens):
        total_tokens = input_tokens + cache_read + cache_write + output_tokens

    cost_raw = usage_raw.get("cost")
    if isinstance(cost_raw, dict):
        cost_usd = _to_float(cost_raw.get("total"))
    elif cost_raw is not None:
        cost_usd = _to_float(cost_raw)
    else:
        cost_usd = _to_float(usage_raw.get("cost_usd"))

    return TokenUsage(
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
    )


def _merge_session_stats(target: SessionStats, src: SessionStats) -> None:
    target.session_files += src.session_files
    target.user_turns += src.user_turns
    target.assistant_turns += src.assistant_turns
    target.compactions += src.compactions
    target.tool_calls += src.tool_calls
    target.tool_errors += src.tool_errors
    target.egg_tool_calls += src.egg_tool_calls
    target.egg_tool_errors += src.egg_tool_errors
    target.wall_sec += src.wall_sec
    target.usage.add(src.usage)


def parse_pi_session_jsonl(path: Path) -> SessionStats:
    """Parse a single Pi session `.jsonl` file into SessionStats.

    Tolerates malformed JSON lines, missing fields, and both nested `message`
    envelopes and flat message records.
    """
    stats = SessionStats()
    if not path.is_file():
        return stats

    stats.session_files = 1
    timestamps: list[float] = []
    call_id_to_name: dict[str, str] = {}

    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return stats

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue

        ts = _parse_timestamp_sec(rec.get("timestamp"))
        if ts is not None:
            timestamps.append(ts)

        rec_type = str(rec.get("type") or "").strip()
        if rec_type == "compaction":
            stats.compactions += 1
            continue

        msg: dict[str, Any] | None = None
        if isinstance(rec.get("message"), dict):
            msg = rec["message"]
        elif "role" in rec:
            msg = rec

        if msg is None:
            continue

        msg_ts = _parse_timestamp_sec(msg.get("timestamp"))
        if msg_ts is not None:
            timestamps.append(msg_ts)

        role = str(msg.get("role") or "").strip()

        if role == "user":
            stats.user_turns += 1
        elif role == "assistant":
            stats.assistant_turns += 1

            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = str(block.get("type") or "").strip()
                    if btype in {"toolCall", "tool_use", "tool-call"}:
                        stats.tool_calls += 1
                        tool_name = str(block.get("name") or "").strip()
                        call_id = block.get("id")
                        if call_id is not None and tool_name:
                            call_id_to_name[str(call_id)] = tool_name
                        if tool_name.startswith("egg_"):
                            stats.egg_tool_calls += 1

            usage_raw = msg.get("usage") if isinstance(msg.get("usage"), dict) else rec.get("usage")
            stats.usage.add(_extract_usage(usage_raw))

        elif role in {"toolResult", "tool_result", "tool"}:
            is_error = bool(msg.get("isError") or msg.get("is_error"))
            if is_error:
                stats.tool_errors += 1
                tool_name = str(
                    msg.get("toolName") or msg.get("tool_name") or msg.get("name") or ""
                ).strip()
                if not tool_name:
                    call_id = msg.get("toolCallId") or msg.get("tool_call_id") or msg.get("id")
                    if call_id is not None:
                        tool_name = call_id_to_name.get(str(call_id), "")
                if tool_name.startswith("egg_"):
                    stats.egg_tool_errors += 1

    if len(timestamps) >= 2:
        stats.wall_sec = max(0.0, max(timestamps) - min(timestamps))

    return stats


def _parse_subzero_index(index_path: Path) -> tuple[int, dict[str, int], dict[str, int]]:
    """Parse `.agents/subzero/index.jsonl` into (worker_count, role_counts, status_counts)."""
    if not index_path.is_file():
        return 0, {}, {}

    records_by_key: dict[str, dict[str, Any]] = {}
    try:
        raw_text = index_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, {}, {}

    for idx, raw_line in enumerate(raw_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue

        worker_key = (
            rec.get("taskId")
            or rec.get("task_id")
            or rec.get("id")
            or rec.get("worker_id")
            or rec.get("workerId")
            or rec.get("agent_id")
            or rec.get("agentId")
            or rec.get("session_id")
            or rec.get("sessionId")
            or f"line-{idx}"
        )
        key = str(worker_key)
        merged = dict(records_by_key.get(key, {}))
        for field, val in rec.items():
            if val is not None and (val != "" or field not in merged):
                merged[field] = val
        records_by_key[key] = merged

    role_counts: dict[str, int] = {}
    status_counts: dict[str, int] = {}
    for rec in records_by_key.values():
        role = str(rec.get("agent") or rec.get("role") or rec.get("agent_name") or "unknown").strip() or "unknown"
        status = str(rec.get("status") or rec.get("state") or "unknown").strip() or "unknown"
        role_counts[role] = role_counts.get(role, 0) + 1
        status_counts[status] = status_counts.get(status, 0) + 1

    return len(records_by_key), role_counts, status_counts


def _resolve_egg_mind_bin(egg_mind_bin: str | None) -> Path | None:
    candidates: list[Path] = []
    if egg_mind_bin and egg_mind_bin.strip():
        raw = egg_mind_bin.strip()
        which_arg = shutil.which(raw) if "/" not in raw and "\\" not in raw else None
        candidates.append(Path(which_arg) if which_arg else Path(raw).expanduser())
    env_bin = os.environ.get("EGG_MIND_BIN", "").strip()
    if env_bin:
        which_env = shutil.which(env_bin) if "/" not in env_bin and "\\" not in env_bin else None
        candidates.append(Path(which_env) if which_env else Path(env_bin).expanduser())
    candidates.append(resolve_default_egg_mind_bin())
    which_default = shutil.which("egg_mind")
    if which_default:
        candidates.append(Path(which_default))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _parse_egg_mind_next_step_output(output: str) -> tuple[str | None, str | None]:
    root_status: str | None = None
    hazards: str | None = None

    m_root = _ROOT_STATUS_RE.search(output)
    if m_root:
        root_status = m_root.group(1).strip()

    m_haz = _HAZARDS_BIN_RE.search(output) or _HAZARDS_ANY_RE.search(output)
    if m_haz:
        hazards = m_haz.group(1).strip()

    return root_status, hazards


def _inspect_egg_memory(
    workspace_dir: Path,
    egg_mind_bin: str | None = None,
) -> tuple[int, str | None, str | None]:
    state_path = workspace_dir / ".egg-memory" / "state.jsonl"
    if not state_path.is_file():
        return 0, None, None

    events = 0
    try:
        for line in state_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                events += 1
    except OSError:
        return 0, None, None

    bin_path = _resolve_egg_mind_bin(egg_mind_bin)
    if bin_path is None:
        return events, None, None

    try:
        proc = subprocess.run(
            [str(bin_path), str(state_path), "next-step", "1500"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
        root_status, hazards = _parse_egg_mind_next_step_output(combined)
        return events, root_status, hazards
    except Exception:
        return events, None, None


def collect_telemetry(
    session_dir: Path | None,
    workspace_dir: Path | None,
    egg_mind_bin: str | None = None,
) -> TelemetrySummary:
    """Collect full main + subzero worker + egg-mind telemetry for a run."""
    summary = TelemetrySummary()

    if session_dir is not None and session_dir.exists():
        for jsonl_path in sorted(session_dir.rglob("*.jsonl")):
            parts = set(jsonl_path.parts)
            if ".egg-memory" in parts:
                continue
            if ".agents" in parts and "subzero" in parts:
                continue
            _merge_session_stats(summary.main, parse_pi_session_jsonl(jsonl_path))

    if workspace_dir is not None and workspace_dir.exists():
        subzero_dir = workspace_dir / ".agents" / "subzero"
        worker_sessions_dir = subzero_dir / "sessions"
        if worker_sessions_dir.exists():
            for jsonl_path in sorted(worker_sessions_dir.rglob("*.jsonl")):
                _merge_session_stats(summary.workers, parse_pi_session_jsonl(jsonl_path))

        worker_count, worker_roles, worker_statuses = _parse_subzero_index(subzero_dir / "index.jsonl")
        summary.worker_count = worker_count if worker_count > 0 else summary.workers.session_files
        summary.worker_roles = worker_roles
        summary.worker_statuses = worker_statuses

        egg_events, egg_root_status, egg_hazards = _inspect_egg_memory(
            workspace_dir,
            egg_mind_bin=egg_mind_bin,
        )
        summary.egg_events = egg_events
        summary.egg_root_status = egg_root_status
        summary.egg_hazards = egg_hazards

    grand = TokenUsage()
    grand.add(summary.main.usage)
    grand.add(summary.workers.usage)
    summary.grand_total_usage = grand

    return summary
