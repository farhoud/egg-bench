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
        provenance=dict(raw.get("provenance") or {}),
    )


def _format_pct_delta(base_val: float, cand_val: float) -> str:
    if base_val == 0:
        if cand_val == 0:
            return "0.0%"
        return "+inf%" if cand_val > 0 else "-inf%"
    pct = ((cand_val - base_val) / abs(base_val)) * 100.0
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.1f}%"


def _is_egg_done(status: str | None) -> bool:
    return bool(status and "done" in status.lower())


def _is_zero_hazards(hazards: str | None) -> bool:
    if not hazards:
        return True
    cleaned = hazards.strip().lower().removeprefix("0b").replace("_", "")
    return bool(cleaned) and set(cleaned) == {"0"}


def find_latest_matching_run(
    runs_root: Path,
    *,
    task_id: str,
    profile: str,
    exclude_run_id: str | None = None,
) -> Path | None:
    """Find the newest completed (non-dry-run) run matching `task_id` and `profile`."""
    root = Path(runs_root).expanduser().resolve()
    if not root.is_dir():
        return None

    # Allow matching base profile name even if candidate profile was suffixed like `eggmind-spec@feat`
    base_profile = profile.split("@", 1)[0]
    candidates: list[tuple[str, Path]] = []

    for child in root.iterdir():
        if not child.is_dir() or child.name.startswith("ab_"):
            continue
        res_file = child / "result.json"
        if not res_file.is_file():
            continue
        try:
            run = load_run_result(res_file)
        except Exception:
            continue
        if exclude_run_id and run.run_id == exclude_run_id:
            continue
        if run.grade.primary_metric_name == "dry_run" or "dry_run" in run.notes:
            continue
        if run.task_id != task_id:
            continue
        if run.profile != profile and run.profile != base_profile:
            continue
        candidates.append((run.started_at or child.name, child))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def compute_run_delta(baseline: RunResult, candidate: RunResult) -> dict[str, Any]:
    """Compute quantitative deltas and regression flags comparing `candidate` against `baseline`."""
    regressions: list[str] = []
    improvements: list[str] = []

    if baseline.grade.passed and not candidate.grade.passed:
        regressions.append("pass status regressed (PASS -> FAIL)")
    elif not baseline.grade.passed and candidate.grade.passed:
        improvements.append("pass status improved (FAIL -> PASS)")

    score_delta = candidate.grade.primary_score - baseline.grade.primary_score
    if score_delta < -1e-9:
        regressions.append(
            f"primary_score dropped ({baseline.grade.primary_score:.4f} -> {candidate.grade.primary_score:.4f})"
        )
    elif score_delta > 1e-9:
        improvements.append(
            f"primary_score improved ({baseline.grade.primary_score:.4f} -> {candidate.grade.primary_score:.4f})"
        )

    if baseline.grade.integrity_ok and not candidate.grade.integrity_ok:
        regressions.append("integrity check regressed (OK -> FAIL)")

    base_mypy = baseline.grade.metrics.get("mypy_errors")
    cand_mypy = candidate.grade.metrics.get("mypy_errors")
    mypy_delta: int | None = None
    if isinstance(base_mypy, (int, float)) and isinstance(cand_mypy, (int, float)):
        mypy_delta = int(cand_mypy) - int(base_mypy)
        if mypy_delta > 0:
            regressions.append(f"mypy_errors increased ({int(base_mypy)} -> {int(cand_mypy)})")
        elif mypy_delta < 0:
            improvements.append(f"mypy_errors decreased ({int(base_mypy)} -> {int(cand_mypy)})")

    if _is_egg_done(baseline.telemetry.egg_root_status) and not _is_egg_done(candidate.telemetry.egg_root_status):
        regressions.append(
            f"egg-mind root status regressed ({baseline.telemetry.egg_root_status} -> {candidate.telemetry.egg_root_status or '-'})"
        )
    if (
        baseline.telemetry.egg_hazards
        and _is_zero_hazards(baseline.telemetry.egg_hazards)
        and candidate.telemetry.egg_hazards
        and not _is_zero_hazards(candidate.telemetry.egg_hazards)
    ):
        regressions.append(
            f"egg-mind hazards regressed ({baseline.telemetry.egg_hazards} -> {candidate.telemetry.egg_hazards})"
        )

    base_tokens = baseline.telemetry.grand_total_usage.total_tokens
    cand_tokens = candidate.telemetry.grand_total_usage.total_tokens
    tokens_delta = cand_tokens - base_tokens
    wall_delta = candidate.wall_sec - baseline.wall_sec

    base_turns = baseline.telemetry.main.assistant_turns + baseline.telemetry.workers.assistant_turns
    cand_turns = candidate.telemetry.main.assistant_turns + candidate.telemetry.workers.assistant_turns
    turns_delta = cand_turns - base_turns

    base_egg_err = baseline.telemetry.main.egg_tool_errors + baseline.telemetry.workers.egg_tool_errors
    cand_egg_err = candidate.telemetry.main.egg_tool_errors + candidate.telemetry.workers.egg_tool_errors

    if not regressions:
        if wall_delta < -5.0 or tokens_delta < 0:
            improvements.append(
                f"efficiency improved (wall {_format_pct_delta(baseline.wall_sec, candidate.wall_sec)}, "
                f"tokens {_format_pct_delta(float(base_tokens), float(cand_tokens))})"
            )

    regressed = len(regressions) > 0
    if regressed:
        verdict = "REGRESSION"
    elif improvements:
        verdict = "PASS (improved)"
    else:
        verdict = "PASS (no regression)"

    return {
        "verdict": verdict,
        "regressed": regressed,
        "regressions": regressions,
        "improvements": improvements,
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "task_id": candidate.task_id,
        "passed": {"baseline": baseline.grade.passed, "candidate": candidate.grade.passed},
        "primary_score": {
            "baseline": baseline.grade.primary_score,
            "candidate": candidate.grade.primary_score,
            "delta": round(score_delta, 6),
        },
        "integrity_ok": {"baseline": baseline.grade.integrity_ok, "candidate": candidate.grade.integrity_ok},
        "mypy_errors": (
            {"baseline": int(base_mypy), "candidate": int(cand_mypy), "delta": mypy_delta}
            if mypy_delta is not None
            else None
        ),
        "wall_sec": {
            "baseline": baseline.wall_sec,
            "candidate": candidate.wall_sec,
            "delta": round(wall_delta, 3),
            "pct": _format_pct_delta(baseline.wall_sec, candidate.wall_sec),
        },
        "grand_total_tokens": {
            "baseline": base_tokens,
            "candidate": cand_tokens,
            "delta": tokens_delta,
            "pct": _format_pct_delta(float(base_tokens), float(cand_tokens)),
        },
        "total_turns": {
            "baseline": base_turns,
            "candidate": cand_turns,
            "delta": turns_delta,
            "pct": _format_pct_delta(float(base_turns), float(cand_turns)),
        },
        "worker_count": {
            "baseline": baseline.telemetry.worker_count,
            "candidate": candidate.telemetry.worker_count,
            "delta": candidate.telemetry.worker_count - baseline.telemetry.worker_count,
        },
        "egg_tool_errors": {
            "baseline": base_egg_err,
            "candidate": cand_egg_err,
            "delta": cand_egg_err - base_egg_err,
        },
    }


def _format_provenance_line(label: str, run: RunResult) -> str:
    prov = run.provenance or {}
    parts = [f"run=`{run.run_id}`", f"profile=`{run.profile}`"]
    if prov.get("egg_mind_ref") or prov.get("egg_mind_short_sha"):
        ref_txt = str(prov.get("egg_mind_ref") or "HEAD")
        sha_txt = str(prov.get("egg_mind_short_sha") or "")
        dirty_txt = " (dirty)" if prov.get("egg_mind_dirty") else ""
        parts.append(f"egg-mind=`{ref_txt}@{sha_txt}`{dirty_txt}" if sha_txt else f"egg-mind=`{ref_txt}`{dirty_txt}")
    if prov.get("subzero_version") or prov.get("subzero_short_sha"):
        sz_ver = str(prov.get("subzero_version") or "")
        sz_ref = str(prov.get("subzero_ref") or "")
        sz_sha = str(prov.get("subzero_short_sha") or "")
        sz_dirty = " (dirty)" if prov.get("subzero_dirty") else ""
        if sz_ref and sz_sha:
            sz_txt = f"{sz_ver} ({sz_ref}@{sz_sha})" if sz_ver else f"{sz_ref}@{sz_sha}"
        elif sz_sha:
            sz_txt = f"{sz_ver} ({sz_sha})" if sz_ver else sz_sha
        else:
            sz_txt = sz_ver
        parts.append(f"subzero=`{sz_txt}`{sz_dirty}")
    if prov.get("docker_image"):
        parts.append(f"image=`{prov['docker_image']}`")
    return f"- **{label}:** " + ", ".join(parts)


def render_regression_markdown(baseline: RunResult, candidate: RunResult) -> str:
    """Render a full Baseline vs Candidate comparison with regression gate & percentage deltas."""
    delta = compute_run_delta(baseline, candidate)
    lines: list[str] = [
        render_ab_markdown([baseline, candidate]).rstrip(),
        "",
        f"## Regression Check: **{delta['verdict']}**",
        "",
        _format_provenance_line("Baseline", baseline),
        _format_provenance_line("Candidate", candidate),
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Passed | {'PASS' if baseline.grade.passed else 'FAIL'} | {'PASS' if candidate.grade.passed else 'FAIL'} | {'REGRESSION' if (baseline.grade.passed and not candidate.grade.passed) else ('IMPROVED' if (not baseline.grade.passed and candidate.grade.passed) else 'same')} |",
        f"| Primary Score ({_escape_md_cell(candidate.grade.primary_metric_name)}) | {baseline.grade.primary_score:.4f} | {candidate.grade.primary_score:.4f} | {delta['primary_score']['delta']:+.4f} |",
        f"| Integrity | {'OK' if baseline.grade.integrity_ok else 'FAIL'} | {'OK' if candidate.grade.integrity_ok else 'FAIL'} | {'REGRESSION' if (baseline.grade.integrity_ok and not candidate.grade.integrity_ok) else 'same'} |",
    ]
    if delta["mypy_errors"] is not None:
        m = delta["mypy_errors"]
        lines.append(f"| MyPy Errors | {m['baseline']} | {m['candidate']} | {m['delta']:+d} |")

    w = delta["wall_sec"]
    t = delta["grand_total_tokens"]
    turns = delta["total_turns"]
    wk = delta["worker_count"]
    ee = delta["egg_tool_errors"]
    lines.extend(
        [
            f"| Wall Time | {_format_duration(w['baseline'])} | {_format_duration(w['candidate'])} | {w['delta']:+.1f}s ({w['pct']}) |",
            f"| Grand Total Tokens | {t['baseline']:,} | {t['candidate']:,} | {t['delta']:+,} ({t['pct']}) |",
            f"| Total Turns (main+workers) | {turns['baseline']} | {turns['candidate']} | {turns['delta']:+d} ({turns['pct']}) |",
            f"| Workers | {wk['baseline']} | {wk['candidate']} | {wk['delta']:+d} |",
            f"| `egg_*` Errors | {ee['baseline']} | {ee['candidate']} | {ee['delta']:+d} |",
            f"| `egg-mind` Root Status | {_escape_md_cell(_format_egg_status(baseline.telemetry))} | {_escape_md_cell(_format_egg_status(candidate.telemetry))} | - |",
        ]
    )

    if delta["regressions"]:
        lines.extend(["", "### Regressions Detected", *(f"- {item}" for item in delta["regressions"])])
    if delta["improvements"]:
        lines.extend(["", "### Improvements", *(f"- {item}" for item in delta["improvements"])])
    lines.append("")
    return "\n".join(lines)


def write_regression_report(
    baseline: RunResult,
    candidate: RunResult,
    out_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Write `regression.md` and `regression.json` into `out_dir` and return delta dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    delta = compute_run_delta(baseline, candidate)
    md_path = out_dir / "regression.md"
    json_path = out_dir / "regression.json"

    md_path.write_text(render_regression_markdown(baseline, candidate), encoding="utf-8")
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "delta": delta,
        "baseline": baseline.to_dict(),
        "candidate": candidate.to_dict(),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path, delta


def render_suite_regression_markdown(
    suite_name: str,
    items: list[tuple[RunResult, RunResult | None]],
    errors: list[dict[str, str]] | None = None,
) -> str:
    """Render a unified multi-task Suite Scorecard + Baseline Regression Delta table."""
    results = [cand for cand, _ in items]
    lines: list[str] = [
        f"# egg-bench Suite Report: `{suite_name}`",
        "",
        render_ab_markdown(results).rstrip(),
    ]

    deltas: list[tuple[RunResult, RunResult | None, dict[str, Any] | None]] = []
    any_regressed = False
    passed_count = sum(1 for r in results if r.grade.passed)
    error_count = len(errors or [])

    for cand, base in items:
        if base is not None:
            d = compute_run_delta(base, cand)
            if d["regressed"]:
                any_regressed = True
            deltas.append((cand, base, d))
        else:
            deltas.append((cand, None, None))

    if any_regressed or error_count > 0:
        overall = "REGRESSION / ERRORS"
    elif passed_count == len(results) and results:
        overall = "ALL PASS"
    else:
        overall = f"{passed_count}/{len(results)} PASSED"

    lines.extend(
        [
            "",
            f"## Suite Summary: **{overall}** ({passed_count}/{len(results)} passed, {error_count} runner error(s))",
            "",
            "| Task | Profile | Baseline → Candidate | Score Δ | Wall Time Δ | Tokens Δ | Workers Δ | `egg-mind` | Verdict |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )

    for cand, base, delta in deltas:
        cand_pass = "PASS" if cand.grade.passed else ("FAIL (timeout)" if cand.timed_out else "FAIL")
        egg_st = _escape_md_cell(_format_egg_status(cand.telemetry))
        if base is None or delta is None:
            lines.append(
                f"| {_escape_md_cell(cand.task_id)} | {_escape_md_cell(cand.profile)} | "
                f"_(no baseline)_ → {cand_pass} | - | {_format_duration(cand.wall_sec)} | "
                f"{cand.telemetry.grand_total_usage.total_tokens:,} | {cand.telemetry.worker_count} | "
                f"{egg_st} | {cand_pass} |"
            )
            continue

        base_pass = "PASS" if base.grade.passed else "FAIL"
        w = delta["wall_sec"]
        t = delta["grand_total_tokens"]
        wk = delta["worker_count"]
        sc = delta["primary_score"]
        verdict = delta["verdict"]
        lines.append(
            f"| {_escape_md_cell(cand.task_id)} | {_escape_md_cell(cand.profile)} | "
            f"{base_pass} → {cand_pass} | {sc['delta']:+.4f} | "
            f"{_format_duration(w['candidate'])} ({w['pct']}) | "
            f"{t['candidate']:,} ({t['pct']}) | {wk['delta']:+d} | "
            f"{egg_st} | **{verdict}** |"
        )

    all_regressions: list[str] = []
    for cand, _, delta in deltas:
        if delta and delta["regressions"]:
            for reg in delta["regressions"]:
                all_regressions.append(f"- **{cand.task_id} ({cand.profile})**: {reg}")
    if all_regressions:
        lines.extend(["", "### Regressions Detected", *all_regressions])

    if errors:
        lines.extend(
            [
                "",
                "### Runner Errors",
                *(f"- **{e['task']} ({e['profile']})**: {e['error']}" for e in errors),
            ]
        )

    lines.append("")
    return "\n".join(lines)


def write_suite_regression_report(
    suite_name: str,
    items: list[tuple[RunResult, RunResult | None]],
    out_dir: Path,
    errors: list[dict[str, str]] | None = None,
) -> tuple[Path, Path, bool]:
    """Write `suite_regression.md` and `suite_regression.json` into `out_dir`; returns `(md, json, any_regressed)`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "suite_regression.md"
    json_path = out_dir / "suite_regression.json"

    md_text = render_suite_regression_markdown(suite_name, items, errors=errors)
    md_path.write_text(md_text, encoding="utf-8")

    entries_json: list[dict[str, Any]] = []
    any_regressed = bool(errors)
    for cand, base in items:
        delta = compute_run_delta(base, cand) if base is not None else None
        if delta and delta["regressed"]:
            any_regressed = True
        entries_json.append(
            {
                "task_id": cand.task_id,
                "profile": cand.profile,
                "candidate_run_id": cand.run_id,
                "baseline_run_id": base.run_id if base is not None else None,
                "passed": cand.grade.passed,
                "delta": delta,
            }
        )

    payload = {
        "suite": suite_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(items),
        "any_regressed": any_regressed,
        "entries": entries_json,
        "errors": list(errors or []),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path, any_regressed
