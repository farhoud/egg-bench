"""A/B Markdown and JSON scorecard generation and run result serialization."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from egg_bench.models import (
    GradeResult,
    RunResult,
    SessionStats,
    TelemetrySummary,
    TokenUsage,
)


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _format_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f}s"
    total_int = int(round(sec))
    hours, rem = divmod(total_int, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def _format_turns(telemetry: TelemetrySummary) -> str:
    main_turns = telemetry.main.assistant_turns
    worker_turns = telemetry.workers.assistant_turns
    if worker_turns > 0:
        return f"{main_turns} (+{worker_turns}w)"
    return str(main_turns)


def _format_egg_status(telemetry: TelemetrySummary) -> str:
    if telemetry.egg_root_status and telemetry.egg_hazards:
        return f"{telemetry.egg_root_status} ({telemetry.egg_hazards})"
    if telemetry.egg_root_status:
        return telemetry.egg_root_status
    if telemetry.egg_hazards:
        return telemetry.egg_hazards
    return "-"


def render_ab_markdown(results: list[RunResult]) -> str:
    """Render a side-by-side GitHub-flavored Markdown comparison table across runs."""
    if not results:
        return "# egg-bench A/B Comparison\n\n_No runs to compare._\n"

    headers = [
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
    ]
    align = [
        "---",
        "---",
        "---",
        "---:",
        "---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---",
        "---",
    ]

    lines: list[str] = [
        "# egg-bench A/B Comparison",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]

    for r in results:
        grade = r.grade
        tel = r.telemetry
        usage = tel.grand_total_usage

        if grade.passed:
            passed_str = "PASS"
        elif r.timed_out:
            passed_str = "FAIL (timeout)"
        else:
            passed_str = "FAIL"

        score_str = f"{grade.primary_score:.4f} ({grade.primary_metric_name})"
        integrity_str = "OK" if grade.integrity_ok else f"FAIL ({len(grade.integrity_issues)})"
        egg_errors = tel.main.egg_tool_errors + tel.workers.egg_tool_errors

        row = [
            _escape_md_cell(r.profile),
            _escape_md_cell(r.task_id),
            passed_str,
            _escape_md_cell(score_str),
            integrity_str,
            _format_duration(r.wall_sec),
            _format_turns(tel),
            f"{usage.input_tokens:,}",
            f"{usage.cache_read_tokens:,}",
            f"{usage.output_tokens:,}",
            f"{usage.total_tokens:,}",
            str(tel.worker_count),
            str(egg_errors),
            _escape_md_cell(_format_egg_status(tel)),
            _escape_md_cell(grade.summary or "-"),
        ]
        lines.append("| " + " | ".join(row) + " |")

    extra_notes: list[str] = []
    for r in results:
        if r.grade.integrity_issues:
            issues = "; ".join(r.grade.integrity_issues)
            extra_notes.append(f"- **{r.profile} / {r.task_id}** integrity issues: {issues}")
        if r.notes:
            extra_notes.append(f"- **{r.profile} / {r.task_id}** notes: {', '.join(r.notes)}")

    if extra_notes:
        lines.extend(["", "## Notes", "", *extra_notes])

    lines.append("")
    return "\n".join(lines)


def write_comparison_report(results: list[RunResult], out_dir: Path) -> tuple[Path, Path]:
    """Write `comparison.md` and `comparison.json` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "comparison.md"
    json_path = out_dir / "comparison.json"

    md_content = render_ab_markdown(results)
    md_path.write_text(md_content, encoding="utf-8")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(results),
        "runs": [r.to_dict() for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path


def _token_usage_from_dict(data: dict[str, Any] | None) -> TokenUsage:
    d = data or {}
    return TokenUsage(
        input_tokens=int(d.get("input_tokens", 0)),
        cache_read_tokens=int(d.get("cache_read_tokens", 0)),
        cache_write_tokens=int(d.get("cache_write_tokens", 0)),
        output_tokens=int(d.get("output_tokens", 0)),
        total_tokens=int(d.get("total_tokens", 0)),
        cost_usd=float(d.get("cost_usd", 0.0)),
    )


def _session_stats_from_dict(data: dict[str, Any] | None) -> SessionStats:
    d = data or {}
    return SessionStats(
        session_files=int(d.get("session_files", 0)),
        user_turns=int(d.get("user_turns", 0)),
        assistant_turns=int(d.get("assistant_turns", 0)),
        compactions=int(d.get("compactions", 0)),
        tool_calls=int(d.get("tool_calls", 0)),
        tool_errors=int(d.get("tool_errors", 0)),
        egg_tool_calls=int(d.get("egg_tool_calls", 0)),
        egg_tool_errors=int(d.get("egg_tool_errors", 0)),
        wall_sec=float(d.get("wall_sec", 0.0)),
        usage=_token_usage_from_dict(d.get("usage")),
    )


def _telemetry_from_dict(data: dict[str, Any] | None) -> TelemetrySummary:
    d = data or {}
    return TelemetrySummary(
        main=_session_stats_from_dict(d.get("main")),
        workers=_session_stats_from_dict(d.get("workers")),
        worker_count=int(d.get("worker_count", 0)),
        worker_roles={str(k): int(v) for k, v in (d.get("worker_roles") or {}).items()},
        worker_statuses={str(k): int(v) for k, v in (d.get("worker_statuses") or {}).items()},
        grand_total_usage=_token_usage_from_dict(d.get("grand_total_usage")),
        egg_root_status=d.get("egg_root_status"),
        egg_hazards=d.get("egg_hazards"),
        egg_events=int(d.get("egg_events", 0)),
    )


def _grade_from_dict(data: dict[str, Any] | None) -> GradeResult:
    d = data or {}
    return GradeResult(
        task_id=str(d.get("task_id", "")),
        suite=str(d.get("suite", "")),
        passed=bool(d.get("passed", False)),
        primary_score=float(d.get("primary_score", 0.0)),
        primary_metric_name=str(d.get("primary_metric_name", "")),
        integrity_ok=bool(d.get("integrity_ok", True)),
        integrity_issues=[str(x) for x in (d.get("integrity_issues") or [])],
        metrics=dict(d.get("metrics") or {}),
        summary=str(d.get("summary", "")),
    )


def load_run_result(run_dir_or_json: Path) -> RunResult:
    """Reconstruct a RunResult from a run directory or explicit `result.json` path."""
    target = Path(run_dir_or_json).expanduser()
    if target.is_dir():
        target = target / "result.json"
    if not target.is_file():
        raise FileNotFoundError(f"Run result JSON not found: {target}")

    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid run result JSON (expected object): {target}")

    return RunResult(
        run_id=str(raw["run_id"]),
        task_id=str(raw["task_id"]),
        suite=str(raw["suite"]),
        profile=str(raw["profile"]),
        started_at=str(raw.get("started_at", "")),
        finished_at=str(raw.get("finished_at", "")),
        wall_sec=float(raw.get("wall_sec", 0.0)),
        exit_code=int(raw.get("exit_code", 0)),
        timed_out=bool(raw.get("timed_out", False)),
        workspace_dir=str(raw.get("workspace_dir", "")),
        run_dir=str(raw.get("run_dir", str(target.parent))),
        grade=_grade_from_dict(raw.get("grade")),
        telemetry=_telemetry_from_dict(raw.get("telemetry")),
        command=[str(c) for c in (raw.get("command") or [])],
        notes=[str(n) for n in (raw.get("notes") or [])],
        ui_requests_handled=int(raw.get("ui_requests_handled", 0)),
        auto_continues_used=int(raw.get("auto_continues_used", 0)),
    )
