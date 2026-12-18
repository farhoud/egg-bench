"""Command-line interface (`egg-bench`) for running, grading, importing, and reporting benchmarks."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Sequence

from egg_bench.adapters import get_adapter
from egg_bench.adapters.mle_bench import MleBenchAdapter
from egg_bench.adapters.terminal_bench import TerminalBenchAdapter
from egg_bench.config import (
    VALID_RUNTIMES,
    VALID_SUITES,
    format_duration_limit,
    list_profiles,
    list_tasks,
    load_profile,
    load_task,
    parse_duration_sec,
    repo_root,
)
from egg_bench.docker_runtime import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_PI_NPM_PACKAGE,
    DEFAULT_REGGIELLM_BASE,
    build_docker_image,
)
from egg_bench.models import PreparedWorkspace
from egg_bench.reporting import load_run_result, render_ab_markdown, write_comparison_report
from egg_bench.runner import apply_parallelism_overrides, execute_batch, execute_single_run
from egg_bench.telemetry import collect_telemetry


def parse_model_parallel_args(items: Sequence[str] | None) -> dict[str, int]:
    """Parse `model=N` CLI override arguments into a validated dict."""
    overrides: dict[str, int] = {}
    if not items:
        return overrides
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Invalid --model-parallel entry {raw!r}; expected format 'model=N'")
        model_name, raw_count = raw.rsplit("=", 1)
        model_name = model_name.strip()
        if not model_name:
            raise ValueError(f"Invalid --model-parallel entry {raw!r}; model name cannot be empty")
        try:
            count = int(raw_count.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid --model-parallel count in {raw!r}; expected integer >= 1") from exc
        if count < 1:
            raise ValueError(f"--model-parallel count for {model_name!r} must be >= 1, got {count}")
        overrides[model_name] = count
    return overrides


def parse_env_args(items: Sequence[str] | None) -> dict[str, str]:
    """Parse `KEY=VALUE` CLI override arguments into a dict."""
    overrides: dict[str, str] = {}
    if not items:
        return overrides
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Invalid --docker-env entry {raw!r}; expected format 'KEY=VALUE'")
        key, val = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --docker-env entry {raw!r}; key cannot be empty")
        overrides[key] = val
    return overrides


def _add_profile_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=None, help="Override Pi model ID")
    parser.add_argument("--thinking", default=None, help="Override Pi thinking level")
    parser.add_argument(
        "--timeout",
        default=None,
        help="Wall-clock timeout (seconds or e.g. '48h', '3d', '0'/'none'/'unlimited')",
    )
    parser.add_argument(
        "--idle-timeout",
        default=None,
        help="Abort if completely silent/stalled for this duration (e.g. '1h', '30m', '0'/'none' to disable)",
    )
    parser.add_argument(
        "--runtime",
        choices=sorted(VALID_RUNTIMES),
        default=None,
        help="Execution runtime: docker (isolated container, default in shipped profiles) or host",
    )
    parser.add_argument(
        "--docker-image",
        default=None,
        help=f"Docker image tag for --runtime docker (default: {DEFAULT_DOCKER_IMAGE})",
    )
    parser.add_argument(
        "--docker-network",
        default=None,
        help="Optional Docker network name (e.g. host)",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Path to .env file containing QOHERENT_API_KEY (default: <repo>/.env)",
    )
    parser.add_argument(
        "--docker-env",
        action="extend",
        nargs="+",
        default=[],
        metavar="KEY=VAL",
        help="Additional environment variable(s) to pass into the container",
    )
    parser.add_argument(
        "--worker-parallel",
        type=int,
        default=None,
        help="Cap subzero child worker concurrency (writes models.parallel in .agents/subzero.yaml)",
    )
    parser.add_argument(
        "--model-parallel",
        action="extend",
        nargs="+",
        default=[],
        metavar="MODEL=N",
        help="Per-model subzero concurrency override(s), e.g. qoherent/qwen3.8-flash-next=2",
    )
    parser.add_argument(
        "--user-input",
        dest="user_input_policy",
        choices=["auto", "cancel", "tty"],
        default=None,
        help="How to handle extension_ui_request / agent questions: auto (default), cancel, or tty",
    )
    parser.add_argument(
        "--max-auto-continues",
        type=int,
        default=None,
        help="Max symmetric auto-continues on transient errors or confirmation pauses (default: 5; 0 disables)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory where run artifacts are written (default: <repo>/runs)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare workspaces and record exact commands without invoking Pi or grading",
    )


def _cmd_list(args: argparse.Namespace) -> int:
    root = repo_root()
    profiles = list_profiles(root=root)
    tasks = list_tasks(root=root, suite=args.suite)

    print("Profiles:")
    if not profiles:
        print("  (none)")
    else:
        for p in profiles:
            wp = f"worker_parallel={p.worker_parallel}" if p.worker_parallel is not None else "worker_parallel=auto"
            print(f"  - {p.name:<16} runtime={p.runtime:<6} mode={p.launch_mode:<5} model={p.model} ({wp}) — {p.description}")

    print()
    header = f"Tasks (suite={args.suite}):" if args.suite else "Tasks:"
    print(header)
    if not tasks:
        print("  (none)")
    else:
        for t in tasks:
            print(f"  - {t.id:<40} timeout={format_duration_limit(t.timeout_sec):<10} — {t.description}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    root = repo_root()
    task = load_task(args.task, root=root)
    profile = load_profile(args.profile, root=root)
    mp_overrides = parse_model_parallel_args(args.model_parallel)
    docker_env_overrides = parse_env_args(args.docker_env)
    parsed_timeout = (
        parse_duration_sec(args.timeout, field_name="--timeout")
        if args.timeout is not None
        else None
    )
    parsed_idle_timeout = (
        parse_duration_sec(args.idle_timeout, field_name="--idle-timeout")
        if args.idle_timeout is not None
        else None
    )
    profile = apply_parallelism_overrides(
        profile,
        worker_parallel=args.worker_parallel,
        model_parallel_overrides=mp_overrides or None,
        model=args.model,
        thinking=args.thinking,
        timeout_sec=parsed_timeout,
        idle_timeout_sec=parsed_idle_timeout,
        user_input_policy=args.user_input_policy,
        max_auto_continues=args.max_auto_continues,
        runtime=args.runtime,
        docker_image=args.docker_image,
        docker_network=args.docker_network,
        env_file=args.env_file,
        docker_env=docker_env_overrides or None,
    )
    if parsed_timeout is not None:
        task = copy.deepcopy(task)
        task.timeout_sec = parsed_timeout

    runs_root = (args.runs_dir or (root / "runs")).expanduser().resolve()
    result = execute_single_run(task, profile, runs_root, dry_run=args.dry_run)
    print(render_ab_markdown([result]))
    print(f"Saved run result: {Path(result.run_dir) / 'result.json'}")
    return 0 if (args.dry_run or result.grade.passed) else 1


def _cmd_ab(args: argparse.Namespace) -> int:
    root = repo_root()
    task_ids: list[str] = []
    if args.task:
        task_ids.append(args.task)
    if args.tasks:
        task_ids.extend(args.tasks)

    deduped_task_ids: list[str] = []
    seen: set[str] = set()
    for tid in task_ids:
        if tid not in seen:
            seen.add(tid)
            deduped_task_ids.append(tid)

    if not deduped_task_ids:
        raise ValueError("`egg-bench ab` requires at least one task via --task or --tasks")
    if args.max_parallel < 1:
        raise ValueError(f"--max-parallel must be >= 1, got {args.max_parallel}")

    mp_overrides = parse_model_parallel_args(args.model_parallel)
    docker_env_overrides = parse_env_args(args.docker_env)
    parsed_timeout = (
        parse_duration_sec(args.timeout, field_name="--timeout")
        if args.timeout is not None
        else None
    )
    parsed_idle_timeout = (
        parse_duration_sec(args.idle_timeout, field_name="--idle-timeout")
        if args.idle_timeout is not None
        else None
    )
    tasks = []
    for tid in deduped_task_ids:
        t = load_task(tid, root=root)
        if parsed_timeout is not None:
            t = copy.deepcopy(t)
            t.timeout_sec = parsed_timeout
        tasks.append(t)

    profiles = []
    for pname in args.profiles:
        p = load_profile(pname, root=root)
        p = apply_parallelism_overrides(
            p,
            worker_parallel=args.worker_parallel,
            model_parallel_overrides=mp_overrides or None,
            model=args.model,
            thinking=args.thinking,
            timeout_sec=parsed_timeout,
            idle_timeout_sec=parsed_idle_timeout,
            user_input_policy=args.user_input_policy,
            max_auto_continues=args.max_auto_continues,
            runtime=args.runtime,
            docker_image=args.docker_image,
            docker_network=args.docker_network,
            env_file=args.env_file,
            docker_env=docker_env_overrides or None,
        )
        profiles.append(p)

    jobs = [(task, profile) for task in tasks for profile in profiles]
    runs_root = (args.runs_dir or (root / "runs")).expanduser().resolve()
    results = execute_batch(
        jobs,
        runs_root=runs_root,
        max_parallel=args.max_parallel,
        dry_run=args.dry_run,
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = runs_root / f"ab_{ts}"
    md_path, json_path = write_comparison_report(results, out_dir)
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved A/B comparison: {md_path} and {json_path}")
    return 0


def _cmd_grade(args: argparse.Namespace) -> int:
    root = repo_root()
    task = load_task(args.task, root=root)
    workspace_dir = Path(args.workspace).expanduser().resolve()
    if not workspace_dir.exists():
        raise FileNotFoundError(f"Workspace path does not exist: {workspace_dir}")

    session_dir = Path(args.session_dir).expanduser().resolve() if args.session_dir else None
    prepared = PreparedWorkspace(
        task_id=task.id,
        suite=task.suite,
        workspace_dir=workspace_dir,
        run_dir=workspace_dir,
        prompt=task.prompt,
    )
    adapter = get_adapter(task.suite)
    grade = adapter.grade(task, prepared)
    telemetry = collect_telemetry(session_dir, workspace_dir)

    if args.json:
        payload = {
            "grade": grade.to_dict(),
            "telemetry": telemetry.to_dict(),
        }
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if grade.passed else "FAIL"
        integrity = "OK" if grade.integrity_ok else f"FAIL ({'; '.join(grade.integrity_issues)})"
        print(f"Task:      {grade.task_id} ({grade.suite})")
        print(f"Result:    {status}")
        print(f"Score:     {grade.primary_score:.4f} ({grade.primary_metric_name})")
        print(f"Integrity: {integrity}")
        if grade.summary:
            print(f"Summary:   {grade.summary}")
        u = telemetry.grand_total_usage
        if u.total_tokens > 0 or telemetry.worker_count > 0 or telemetry.egg_events > 0:
            print(
                f"Telemetry: turns={telemetry.main.assistant_turns} "
                f"(+{telemetry.workers.assistant_turns}w), workers={telemetry.worker_count}, "
                f"tokens={u.total_tokens:,} (in={u.input_tokens:,}, cache={u.cache_read_tokens:,}, out={u.output_tokens:,})"
            )
            if telemetry.egg_root_status or telemetry.egg_hazards or telemetry.egg_events:
                print(
                    f"egg-mind:  events={telemetry.egg_events}, "
                    f"root_status={telemetry.egg_root_status or '-'}, "
                    f"hazards={telemetry.egg_hazards or '-'}"
                )
    return 0 if grade.passed else 1


def _cmd_report(args: argparse.Namespace) -> int:
    results = [load_run_result(Path(p)) for p in args.runs]
    md = render_ab_markdown(results)
    if args.out is not None:
        out_path = Path(args.out).expanduser().resolve()
        if out_path.suffix.lower() == ".md":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md, encoding="utf-8")
        else:
            write_comparison_report(results, out_path)
    print(md)
    return 0


def _cmd_import_tb(args: argparse.Namespace) -> int:
    root = repo_root()
    out_path = Path(args.out).expanduser().resolve() if args.out else None
    written = TerminalBenchAdapter.import_task(
        source_task_dir=Path(args.source_task_dir),
        tasks_root=root / "tasks",
        task_id=args.id,
        out_path=out_path,
    )
    print(f"Imported Terminal-Bench task YAML: {written}")
    return 0


def _cmd_import_mle(args: argparse.Namespace) -> int:
    root = repo_root()
    out_arg: Path | None = Path(args.out).expanduser().resolve() if args.out else None
    output_dir: Path | None = None
    explicit_file: Path | None = None
    if out_arg is not None:
        if out_arg.suffix.lower() in {".yaml", ".yml"}:
            output_dir = out_arg.parent
            explicit_file = out_arg
        else:
            output_dir = out_arg

    written = MleBenchAdapter.import_task(
        data_dir=Path(args.data_dir),
        slug=args.id,
        metric=args.metric,
        direction=args.direction,
        id_column=args.id_col,
        target_column=args.target_col,
        bronze=args.bronze,
        silver=args.silver,
        gold=args.gold,
        output_dir=output_dir,
        root=root,
    )
    if explicit_file is not None and written.resolve() != explicit_file.resolve():
        explicit_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(written), str(explicit_file))
        written = explicit_file

    print(f"Imported MLE-bench task YAML: {written}")
    return 0


def _cmd_docker_build(args: argparse.Namespace) -> int:
    root = repo_root()
    reggie_dir = Path(args.reggiellm_dir) if args.reggiellm_dir else None
    cmd = build_docker_image(
        image=args.image,
        pi_package=args.pi_package,
        reggiellm_base=args.reggiellm_base,
        reggiellm_dir=reggie_dir,
        use_local_reggiellm=not args.no_local_reggiellm,
        no_cache=args.no_cache,
        dry_run=args.dry_run,
        root=root,
    )
    if args.dry_run:
        print("Dry-run docker build command:")
        print(" ".join(cmd))
    else:
        print(f"Built isolated Docker image: {args.image}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="egg-bench",
        description="Automated A/B benchmark harness for Pi, egg-mind, and subzero.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # docker-build
    p_db = sub.add_parser(
        "docker-build",
        help="Build the isolated Docker image bundling Pi, reggiellm-pi, egg-mind, and subzero",
    )
    p_db.add_argument(
        "--image",
        default=DEFAULT_DOCKER_IMAGE,
        help=f"Docker image tag to build (default: {DEFAULT_DOCKER_IMAGE})",
    )
    p_db.add_argument(
        "--pi-package",
        default=DEFAULT_PI_NPM_PACKAGE,
        help=f"Pi npm package spec to install in container (default: {DEFAULT_PI_NPM_PACKAGE})",
    )
    p_db.add_argument(
        "--reggiellm-base",
        default=DEFAULT_REGGIELLM_BASE,
        help=f"Base URL serving reggiellm-pi release.json (default: {DEFAULT_REGGIELLM_BASE})",
    )
    p_db.add_argument(
        "--reggiellm-dir",
        default=None,
        help="Optional local reggiellm-pi package directory to stage instead of fetching from qdash",
    )
    p_db.add_argument(
        "--no-local-reggiellm",
        action="store_true",
        help="Always fetch reggiellm-pi from qdash during docker build instead of staging ~/.pi/reggiellm-pi",
    )
    p_db.add_argument("--no-cache", action="store_true", help="Pass --no-cache to docker build")
    p_db.add_argument("--dry-run", action="store_true", help="Stage context and print docker build command without running")
    p_db.set_defaults(func=_cmd_docker_build)

    # list
    p_list = sub.add_parser("list", help="List available agent profiles and benchmark tasks")
    p_list.add_argument(
        "--suite",
        choices=sorted(VALID_SUITES),
        default=None,
        help="Filter tasks by benchmark suite",
    )
    p_list.set_defaults(func=_cmd_list)

    # run
    p_run = sub.add_parser("run", help="Run a single benchmark task with one agent profile")
    p_run.add_argument("--task", required=True, help="Task ID (e.g. commit0/minitorch) or YAML path")
    p_run.add_argument("--profile", required=True, help="Profile name (e.g. vanilla, eggmind) or YAML path")
    _add_profile_override_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    # ab
    p_ab = sub.add_parser("ab", help="Run an A/B comparison across profiles and tasks")
    p_ab.add_argument("--task", default=None, help="Single task ID or YAML path")
    p_ab.add_argument("--tasks", nargs="+", default=None, help="One or more task IDs or YAML paths")
    p_ab.add_argument(
        "--profiles",
        nargs="+",
        required=True,
        help="Two or more agent profile names or YAML paths",
    )
    p_ab.add_argument(
        "--max-parallel",
        type=int,
        default=1,
        help="Maximum concurrent runs across the batch (default: 1, strictly sequential)",
    )
    _add_profile_override_args(p_ab)
    p_ab.set_defaults(func=_cmd_ab)

    # grade
    p_grade = sub.add_parser("grade", help="Grade an existing workspace and summarize telemetry")
    p_grade.add_argument("--task", required=True, help="Task ID or YAML path")
    p_grade.add_argument("--workspace", required=True, help="Path to existing workspace directory")
    p_grade.add_argument("--session-dir", default=None, help="Optional Pi --session-dir path for telemetry")
    p_grade.add_argument("--json", action="store_true", help="Output grade and telemetry as JSON")
    p_grade.set_defaults(func=_cmd_grade)

    # report
    p_report = sub.add_parser("report", help="Render an A/B Markdown scorecard from completed runs")
    p_report.add_argument("runs", nargs="+", help="One or more run directories or result.json paths")
    p_report.add_argument("--out", default=None, help="Optional output directory or .md file path")
    p_report.set_defaults(func=_cmd_report)

    # import-tb
    p_tb = sub.add_parser("import-tb", help="Import a Terminal-Bench / Harbor task directory")
    p_tb.add_argument("source_task_dir", help="Path to Terminal-Bench task directory")
    p_tb.add_argument("--id", default=None, help="Optional task ID or slug")
    p_tb.add_argument("--out", default=None, help="Optional output YAML file path")
    p_tb.set_defaults(func=_cmd_import_tb)

    # import-mle
    p_mle = sub.add_parser("import-mle", help="Import a prepared MLE-bench competition directory")
    p_mle.add_argument("data_dir", help="Path to prepared MLE-bench data directory (containing public/ and private/)")
    p_mle.add_argument("--id", default=None, help="Competition slug (default: data_dir basename)")
    p_mle.add_argument("--metric", required=True, help="Evaluation metric (e.g. accuracy, roc_auc, rmse)")
    p_mle.add_argument(
        "--direction",
        choices=["max", "min"],
        default=None,
        help="Optimization direction (max or min)",
    )
    p_mle.add_argument("--id-col", default=None, help="ID column name (auto-detected if omitted)")
    p_mle.add_argument("--target-col", default=None, help="Target column name (auto-detected if omitted)")
    p_mle.add_argument("--bronze", type=float, default=None, help="Bronze medal threshold")
    p_mle.add_argument("--silver", type=float, default=None, help="Silver medal threshold")
    p_mle.add_argument("--gold", type=float, default=None, help="Gold medal threshold")
    p_mle.add_argument("--out", default=None, help="Optional output YAML file path or directory")
    p_mle.set_defaults(func=_cmd_import_mle)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"egg-bench error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
