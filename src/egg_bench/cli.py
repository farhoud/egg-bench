"""Command-line interface (`egg-bench`) for running, grading, importing, and reporting benchmarks."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

from egg_bench.adapters import get_adapter
from egg_bench.adapters.mle_bench import MleBenchAdapter, VALID_PREPARE_SOURCES
from egg_bench.adapters.terminal_bench import TerminalBenchAdapter
from egg_bench.config import (
    VALID_RUNTIMES,
    VALID_SUITES,
    format_duration_limit,
    list_profiles,
    list_suites,
    list_tasks,
    load_profile,
    load_suite,
    load_task,
    parse_duration_sec,
    repo_root,
)
from egg_bench.docker_runtime import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_PI_NPM_PACKAGE,
    DEFAULT_REGGIELLM_BASE,
    build_docker_image,
    ensure_egg_mind_ref_image,
)
from egg_bench.models import PreparedWorkspace, RunResult
from egg_bench.reporting import (
    baselines_file_path,
    compute_run_delta,
    extract_run_model,
    find_cached_run,
    find_latest_matching_run,
    find_reference_run,
    load_pinned_baselines,
    load_run_result,
    pin_baseline_run,
    render_ab_markdown,
    render_regression_markdown,
    resolve_pinned_run,
    unpin_baseline_run,
    write_comparison_report,
    write_regression_report,
    write_suite_regression_report,
)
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
        "--egg-mind-ref",
        default=None,
        help="Run against a specific `egg-mind` git branch, tag, or commit SHA (builds/reuses a ref-tagged Docker image without touching your egg-mind working tree)",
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
        "--no-auto-prepare",
        action="store_true",
        help="Disable automatic dataset download/preparation for MLE-bench tasks",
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

    suites = list_suites(root=root)
    if suites and not args.suite:
        print()
        print("Suites:")
        for s in suites:
            job_count = sum(len(e.profiles) for e in s.entries)
            meta_bits = [f"compare_to={s.compare_to or 'none'}"]
            if s.reference_profile:
                meta_bits.append(f"ref={s.reference_profile}")
            if s.reuse_profiles:
                meta_bits.append(f"reuse={','.join(s.reuse_profiles)}")
            print(f"  - {s.name:<16} jobs={job_count:<3} ({', '.join(meta_bits)}) — {s.description}")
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
        egg_mind_ref=args.egg_mind_ref,
    )
    if parsed_timeout is not None or args.no_auto_prepare:
        task = copy.deepcopy(task)
        if parsed_timeout is not None:
            task.timeout_sec = parsed_timeout
        if args.no_auto_prepare:
            task.raw["auto_prepare"] = False

    runs_root = (args.runs_dir or (root / "runs")).expanduser().resolve()

    baseline_path: Path | None = None
    if args.compare_to:
        if args.compare_to.strip().lower() == "latest":
            baseline_path = find_latest_matching_run(runs_root, task_id=task.id, profile=profile.name)
            if baseline_path is None:
                print(
                    f"NOTE: --compare-to latest found no prior completed run for {task.id} / {profile.name} under {runs_root}",
                    file=sys.stderr,
                )
        else:
            baseline_path = Path(args.compare_to).expanduser().resolve()
            if not baseline_path.exists():
                raise FileNotFoundError(f"--compare-to path not found: {baseline_path}")

    result = execute_single_run(task, profile, runs_root, dry_run=args.dry_run)

    regressed = False
    if baseline_path is not None and not args.dry_run:
        baseline = load_run_result(baseline_path)
        reg_md, reg_json, delta = write_regression_report(baseline, result, Path(result.run_dir))
        print(reg_md.read_text(encoding="utf-8"))
        print(f"Saved regression report: {reg_md} and {reg_json}")
        regressed = bool(delta["regressed"])
    else:
        print(render_ab_markdown([result]))

    print(f"Saved run result: {Path(result.run_dir) / 'result.json'}")
    if args.fail_on_regression and regressed:
        return 2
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
        if parsed_timeout is not None or args.no_auto_prepare:
            t = copy.deepcopy(t)
            if parsed_timeout is not None:
                t.timeout_sec = parsed_timeout
            if args.no_auto_prepare:
                t.raw["auto_prepare"] = False
        tasks.append(t)

    ref_list = [r.strip() for r in (args.egg_mind_refs or []) if r and r.strip()]
    profiles = []
    for pname in args.profiles:
        base_p = load_profile(pname, root=root)
        # Profiles with no_extensions (e.g. vanilla) do not load egg-mind, so do not duplicate per --egg-mind-ref
        if base_p.no_extensions:
            target_refs: list[str | None] = [None]
        else:
            target_refs = ref_list if ref_list else [args.egg_mind_ref]
        for ref_item in target_refs:
            p = apply_parallelism_overrides(
                base_p,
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
                egg_mind_ref=ref_item,
            )
            if ref_list and ref_item:
                p.name = f"{base_p.name}@{ref_item}"
            profiles.append(p)

    jobs = [(task, profile) for task in tasks for profile in profiles]
    runs_root = (args.runs_dir or (root / "runs")).expanduser().resolve()
    baselines_path = Path(args.baselines).expanduser().resolve() if args.baselines else None
    reuse_profiles: set[str] = set(args.reuse_profile or [])
    if args.reuse_vanilla:
        reuse_profiles.add("vanilla")

    cached_by_idx: dict[int, RunResult] = {}
    to_run_indices: list[int] = []
    to_run_jobs: list[tuple[Any, Any]] = []
    for idx, (task, profile) in enumerate(jobs):
        base_name = profile.name.split("@", 1)[0]
        if base_name in reuse_profiles and not args.dry_run:
            cached_path, src = find_cached_run(
                runs_root,
                task_id=task.id,
                profile=base_name,
                model=profile.model,
                thinking=profile.thinking,
                require_passed=True,
                baselines_path=baselines_path,
            )
            if cached_path is not None:
                cached_res = load_run_result(cached_path)
                cached_by_idx[idx] = cached_res
                print(
                    f"[cache hit] Reusing {src} {task.id} ({base_name}): {cached_res.run_id} "
                    f"(model={extract_run_model(cached_res) or profile.model})",
                    file=sys.stderr,
                )
                continue
        to_run_indices.append(idx)
        to_run_jobs.append((task, profile))

    fresh_results = execute_batch(
        to_run_jobs,
        runs_root=runs_root,
        max_parallel=args.max_parallel,
        dry_run=args.dry_run,
    )
    results_ordered: list[RunResult | None] = [None] * len(jobs)
    for idx, res in cached_by_idx.items():
        results_ordered[idx] = res
    for idx, res in zip(to_run_indices, fresh_results):
        results_ordered[idx] = res
    results = [r for r in results_ordered if r is not None]

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = runs_root / f"ab_{ts}"
    md_path, json_path = write_comparison_report(results, out_dir)
    if len(results) == 2 and results[0].task_id == results[1].task_id and not args.dry_run:
        reg_md, reg_json, _ = write_regression_report(results[0], results[1], out_dir)
        print(reg_md.read_text(encoding="utf-8"))
        print(f"Saved A/B comparison: {md_path}, {json_path}, and {reg_md} ({reg_json})")
    else:
        print(md_path.read_text(encoding="utf-8"))
        print(f"Saved A/B comparison: {md_path} and {json_path}")
    return 0


def _cmd_suite(args: argparse.Namespace) -> int:
    root = repo_root()
    suite_spec = load_suite(args.suite_name, root=root)

    effective_max_parallel = (
        args.max_parallel if args.max_parallel is not None else suite_spec.max_parallel
    )
    if effective_max_parallel < 1:
        raise ValueError(f"--max-parallel must be >= 1, got {effective_max_parallel}")

    cli_mp_overrides = parse_model_parallel_args(args.model_parallel)
    merged_mp_overrides = dict(suite_spec.model_parallel or {})
    merged_mp_overrides.update(cli_mp_overrides)
    effective_wp = (
        args.worker_parallel if args.worker_parallel is not None else suite_spec.worker_parallel
    )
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

    only_tasks = set(args.tasks or [])
    skip_tasks = set(args.skip_tasks or [])
    ref_list = [r.strip() for r in (args.egg_mind_refs or []) if r and r.strip()]

    runs_root = (args.runs_dir or (root / "runs")).expanduser().resolve()
    baselines_path = Path(args.baselines).expanduser().resolve() if args.baselines else None
    raw_compare_to = args.compare_to if args.compare_to is not None else suite_spec.compare_to
    compare_mode = (raw_compare_to or "").strip().lower()
    if compare_mode in {"", "none", "off", "false"}:
        compare_mode = ""

    raw_ref_profile = (
        args.reference_profile
        if args.reference_profile is not None
        else suite_spec.reference_profile
    )
    effective_ref_profile = (raw_ref_profile or "").strip()
    if effective_ref_profile.lower() in {"", "none", "off", "false"}:
        effective_ref_profile = ""

    if args.no_cache:
        effective_reuse_profiles: set[str] = set()
    else:
        effective_reuse_profiles = set(suite_spec.reuse_profiles or []) | set(args.reuse_profile or [])

    # Each planned job: (task, profile, base_profile_name, baseline_path, cached_path, cached_source)
    jobs: list[tuple[Any, Any, str, Path | None, Path | None, str]] = []
    seen_docker_refs: set[str] = set()
    for entry in suite_spec.entries:
        if only_tasks and entry.task not in only_tasks:
            continue
        if entry.task in skip_tasks:
            continue
        task = load_task(entry.task, root=root)
        if parsed_timeout is not None or args.no_auto_prepare:
            task = copy.deepcopy(task)
            if parsed_timeout is not None:
                task.timeout_sec = parsed_timeout
            if args.no_auto_prepare:
                task.raw["auto_prepare"] = False

        for pname in entry.profiles:
            base_p = load_profile(pname, root=root)
            if base_p.no_extensions:
                target_refs: list[str | None] = [None]
            else:
                target_refs = ref_list if ref_list else [args.egg_mind_ref]
            for ref_item in target_refs:
                p = apply_parallelism_overrides(
                    base_p,
                    worker_parallel=effective_wp,
                    model_parallel_overrides=merged_mp_overrides or None,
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
                    egg_mind_ref=ref_item,
                )
                if ref_list and ref_item:
                    p.name = f"{base_p.name}@{ref_item}"

                cached_path: Path | None = None
                cached_source = ""
                if base_p.name in effective_reuse_profiles:
                    cached_path, cached_source = find_cached_run(
                        runs_root,
                        task_id=task.id,
                        profile=base_p.name,
                        model=p.model,
                        thinking=p.thinking,
                        require_passed=True,
                        baselines_path=baselines_path,
                    )

                if (
                    cached_path is None
                    and ref_item
                    and ref_item not in seen_docker_refs
                    and (p.runtime or "host").strip().lower() == "docker"
                    and p.docker_image in {"", DEFAULT_DOCKER_IMAGE}
                ):
                    ensure_egg_mind_ref_image(ref_item, root=root, dry_run=args.dry_run)
                    seen_docker_refs.add(ref_item)

                baseline_path: Path | None = None
                if compare_mode == "latest":
                    baseline_path = find_latest_matching_run(
                        runs_root,
                        task_id=task.id,
                        profile=base_p.name,
                    )
                elif compare_mode == "pinned":
                    baseline_path = resolve_pinned_run(
                        runs_root,
                        task_id=task.id,
                        profile=base_p.name,
                        baselines_path=baselines_path,
                    )
                jobs.append((task, p, base_p.name, baseline_path, cached_path, cached_source))

    if not jobs:
        raise ValueError(f"Suite '{suite_spec.name}' matched 0 jobs after task filters")

    cached_count = sum(1 for item in jobs if item[4] is not None)
    print(
        f"Running suite '{suite_spec.name}' ({len(jobs)} job(s), {cached_count} cache hit(s), "
        f"max_parallel={effective_max_parallel}, compare_to={compare_mode or 'none'}, "
        f"reference_profile={effective_ref_profile or 'none'})...",
        file=sys.stderr,
    )

    completed_items: list[tuple[RunResult, RunResult | None]] = []
    cached_run_ids: set[str] = set()
    errors: list[dict[str, str]] = []

    if effective_max_parallel == 1:
        for idx, (task, profile, base_name, baseline_path, cached_path, cached_source) in enumerate(jobs, start=1):
            if cached_path is not None:
                cached_res = load_run_result(cached_path)
                cached_run_ids.add(cached_res.run_id)
                print(
                    f"[{idx}/{len(jobs)}] Reusing {cached_source} {task.id} ({base_name}): "
                    f"{cached_res.run_id} (model={extract_run_model(cached_res) or profile.model})",
                    file=sys.stderr,
                )
                completed_items.append((cached_res, None))
                continue

            print(
                f"[{idx}/{len(jobs)}] Starting {task.id} ({profile.name})...",
                file=sys.stderr,
            )
            try:
                res = execute_single_run(task, profile, runs_root, dry_run=args.dry_run)
                base_res = (
                    load_run_result(baseline_path)
                    if (baseline_path is not None and not args.dry_run)
                    else None
                )
                if base_res is not None:
                    write_regression_report(base_res, res, Path(res.run_dir))
                completed_items.append((res, base_res))
            except Exception as exc:
                if args.stop_on_error:
                    raise
                print(
                    f"[{idx}/{len(jobs)}] ERROR in {task.id} ({profile.name}): {exc}",
                    file=sys.stderr,
                )
                errors.append({"task": task.id, "profile": profile.name, "error": str(exc)})
    else:
        ordered_items: list[tuple[RunResult, RunResult | None] | None] = [None] * len(jobs)
        to_run_indices: list[int] = []
        to_run_jobs: list[tuple[Any, Any]] = []
        for idx, (task, profile, base_name, _baseline_path, cached_path, cached_source) in enumerate(jobs):
            if cached_path is not None:
                cached_res = load_run_result(cached_path)
                cached_run_ids.add(cached_res.run_id)
                print(
                    f"[{idx + 1}/{len(jobs)}] Reusing {cached_source} {task.id} ({base_name}): "
                    f"{cached_res.run_id} (model={extract_run_model(cached_res) or profile.model})",
                    file=sys.stderr,
                )
                ordered_items[idx] = (cached_res, None)
            else:
                to_run_indices.append(idx)
                to_run_jobs.append((task, profile))

        batch_results = execute_batch(
            to_run_jobs,
            runs_root=runs_root,
            max_parallel=effective_max_parallel,
            dry_run=args.dry_run,
        )
        for idx, res in zip(to_run_indices, batch_results):
            baseline_path = jobs[idx][3]
            base_res = (
                load_run_result(baseline_path)
                if (baseline_path is not None and not args.dry_run)
                else None
            )
            if base_res is not None:
                write_regression_report(base_res, res, Path(res.run_dir))
            ordered_items[idx] = (res, base_res)
        completed_items = [item for item in ordered_items if item is not None]

    # Resolve read-only reference runs (e.g. cached/pinned vanilla) for side-by-side comparison
    references: dict[str, tuple[RunResult, str]] | None = None
    if effective_ref_profile:
        references = {}
        ref_base_name = effective_ref_profile.split("@", 1)[0]
        # Prefer any reference-profile run already included in this suite (reused or freshly run)
        for cand, _ in completed_items:
            if cand.profile.split("@", 1)[0] == ref_base_name:
                src = "cached" if cand.run_id in cached_run_ids else "this suite"
                references[cand.task_id] = (cand, src)
        # Fill in remaining tasks from pinned/cached runs on disk (zero extra runs!)
        for cand, _ in completed_items:
            if cand.task_id in references:
                continue
            ref_path, ref_src = find_reference_run(
                runs_root,
                task_id=cand.task_id,
                profile=ref_base_name,
                preferred_model=extract_run_model(cand),
                baselines_path=baselines_path,
            )
            if ref_path is not None:
                references[cand.task_id] = (load_run_result(ref_path), ref_src)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = runs_root / f"suite_{suite_spec.name}_{ts}"
    all_results = [cand for cand, _ in completed_items]
    comp_md, comp_json = write_comparison_report(all_results, out_dir)
    suite_md, suite_json, any_regressed = write_suite_regression_report(
        suite_spec.name,
        completed_items,
        out_dir,
        errors=errors,
        reference_profile=effective_ref_profile or None,
        references=references,
        cached_run_ids=cached_run_ids,
    )
    print(suite_md.read_text(encoding="utf-8"))
    print(f"Saved suite reports: {suite_md}, {suite_json}, {comp_md}, {comp_json}")

    if args.fail_on_regression and any_regressed:
        return 2
    if errors:
        return 1
    if not args.dry_run and any(not r.grade.passed for r in all_results):
        return 1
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


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = load_run_result(Path(args.baseline))
    candidate_arg = args.candidate.strip()
    if candidate_arg.lower() == "latest":
        runs_root = (args.runs_dir or (repo_root() / "runs")).expanduser().resolve()
        found = find_latest_matching_run(
            runs_root,
            task_id=baseline.task_id,
            profile=baseline.profile,
            exclude_run_id=baseline.run_id,
        )
        if found is None:
            raise FileNotFoundError(
                f"No newer completed run found for {baseline.task_id} / {baseline.profile} under {runs_root}"
            )
        candidate = load_run_result(found)
    else:
        candidate = load_run_result(Path(candidate_arg))

    delta = compute_run_delta(baseline, candidate)
    md = render_regression_markdown(baseline, candidate)
    if args.out is not None:
        out_path = Path(args.out).expanduser().resolve()
        if out_path.suffix.lower() == ".md":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md, encoding="utf-8")
        else:
            write_regression_report(baseline, candidate, out_path)
    if args.json:
        print(json.dumps(delta, indent=2))
    else:
        print(md)
    if args.fail_on_regression and delta["regressed"]:
        return 2
    return 0


def _cmd_pin(args: argparse.Namespace) -> int:
    root = repo_root()
    runs_root = (args.runs_dir or (root / "runs")).expanduser().resolve()
    explicit = Path(args.baselines).expanduser().resolve() if args.baselines else None

    if args.unpin:
        task_id, profile = args.unpin
        removed = unpin_baseline_run(runs_root, task_id, profile, explicit=explicit)
        if removed:
            print(f"Unpinned {task_id} ({profile}) from {baselines_file_path(runs_root, explicit)}")
            return 0
        print(f"No pinned baseline found for {task_id} ({profile})", file=sys.stderr)
        return 1

    if args.run_dir:
        written, run = pin_baseline_run(runs_root, Path(args.run_dir), explicit=explicit)
        model_str = extract_run_model(run) or "unknown"
        status = "PASS" if run.grade.passed else "FAIL"
        print(
            f"Pinned {run.task_id} ({run.profile.split('@', 1)[0]}) -> {run.run_id} "
            f"[{status}, score={run.grade.primary_score:.4f}, model={model_str}] in {written}"
        )
        return 0

    # Default / --list: display pinned baselines
    path = baselines_file_path(runs_root, explicit)
    pinned = load_pinned_baselines(runs_root, explicit)
    if not pinned:
        print(f"No pinned baselines found ({path}).")
        print("Pin a run with: egg-bench pin runs/<run_id>")
        return 0

    print(f"Pinned baselines ({path}):")
    for task_id, prof_map in sorted(pinned.items()):
        for profile, ref in sorted(prof_map.items()):
            resolved = resolve_pinned_run(
                runs_root,
                task_id=task_id,
                profile=profile,
                baselines_path=explicit,
            )
            if resolved is None:
                print(f"  - {task_id:<38} {profile:<14} -> {ref} (MISSING)")
                continue
            run = load_run_result(resolved)
            status = "PASS" if run.grade.passed else "FAIL"
            model_str = extract_run_model(run) or "unknown"
            print(
                f"  - {task_id:<38} {profile:<14} -> {run.run_id} "
                f"({status}, score={run.grade.primary_score:.4f}, model={model_str})"
            )
    return 0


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


def _cmd_prepare_tb(args: argparse.Namespace) -> int:
    root = repo_root()
    target = args.target.strip()
    task = None
    for candidate in (target, f"terminal_bench/{target}" if "/" not in target else ""):
        if not candidate:
            continue
        try:
            loaded = load_task(candidate, root=root)
        except FileNotFoundError:
            continue
        if loaded.suite == "terminal_bench":
            task = loaded
            break
        raise ValueError(f"Task '{loaded.id}' belongs to suite '{loaded.suite}', expected 'terminal_bench'")

    slug = (
        task.id.split("/", 1)[-1]
        if task is not None and "/" in task.id
        else (target.split("/", 1)[-1] if "/" in target else target)
    )
    repo_url = (
        args.repo_url
        or (str(task.raw.get("repo_url") or "").strip() if task is not None else "")
        or "https://github.com/laude-institute/terminal-bench-2.git"
    )
    repo_ref = (
        args.repo_ref
        or (str(task.raw.get("repo_ref") or "").strip() if task is not None else "")
        or "main"
    )
    repo_subdir = (
        args.repo_subdir
        or (str(task.raw.get("repo_subdir") or "").strip() if task is not None else "")
        or slug
    )
    dest_dir = Path(args.dest_dir) if args.dest_dir else None
    local_mirror = Path(args.local_mirror) if args.local_mirror else None
    if local_mirror is None and task is not None and str(task.raw.get("local_mirror") or "").strip():
        local_mirror = Path(str(task.raw["local_mirror"]))

    prepared_dir = TerminalBenchAdapter.prepare_task_dir(
        slug=slug,
        repo_url=repo_url,
        repo_subdir=repo_subdir,
        repo_ref=repo_ref,
        dest_dir=dest_dir,
        local_mirror=local_mirror,
        force=args.force,
        root=root,
    )
    print(f"Prepared Terminal-Bench task ({slug}): {prepared_dir}")
    if args.write_task:
        written = TerminalBenchAdapter.import_task(
            source_task_dir=prepared_dir,
            tasks_root=root / "tasks",
            task_id=f"terminal_bench/{slug}",
        )
        print(f"Wrote Terminal-Bench task YAML: {written}")
    return 0


def _cmd_prepare_mle(args: argparse.Namespace) -> int:
    root = repo_root()
    target = str(args.target).strip()

    # Try resolving target as an existing mle_bench task YAML first
    task = None
    for candidate in (target, f"mle_bench/{target}" if "/" not in target else ""):
        if not candidate:
            continue
        try:
            loaded = load_task(candidate, root=root)
        except FileNotFoundError:
            continue
        if loaded.suite == "mle_bench":
            task = loaded
            break
        raise ValueError(f"Task '{loaded.id}' belongs to suite '{loaded.suite}', expected 'mle_bench'")

    prep_cfg = (
        task.raw.get("prepare")
        if task is not None and isinstance(task.raw.get("prepare"), dict)
        else {}
    )
    competition = (
        str(task.raw.get("competition") or task.id.split("/", 1)[-1]).strip()
        if task is not None
        else target
    )
    dest_dir = (
        Path(args.data_dir)
        if args.data_dir
        else (Path(str(task.raw["data_dir"])) if task is not None and str(task.raw.get("data_dir") or "").strip() else None)
    )
    medals: dict[str, float] = {}
    if task is not None and isinstance(task.raw.get("medals"), dict):
        for tier in ("bronze", "silver", "gold"):
            if task.raw["medals"].get(tier) is not None:
                medals[tier] = float(task.raw["medals"][tier])
    for tier, val in (("bronze", args.bronze), ("silver", args.silver), ("gold", args.gold)):
        if val is not None:
            medals[tier] = float(val)

    metric = args.metric or (str(task.raw.get("metric") or "").strip() if task is not None else None) or None
    direction = args.direction or (str(task.raw.get("direction") or "").strip() if task is not None else None) or None
    id_col = args.id_col or (str(task.raw.get("id_column") or "").strip() if task is not None else None) or None
    target_col = args.target_col or (str(task.raw.get("target_column") or "").strip() if task is not None else None) or None
    gt_file = (
        str(task.raw.get("ground_truth_file") or "test_labels.csv").strip()
        if task is not None
        else "test_labels.csv"
    )
    public_subdir = str(task.raw.get("public_subdir") or "public").strip() if task is not None else "public"
    private_subdir = str(task.raw.get("private_subdir") or "private").strip() if task is not None else "private"
    source = args.source or str(prep_cfg.get("source") or "auto")
    test_size = args.test_size if args.test_size is not None else float(prep_cfg.get("test_size", 0.2))
    seed = args.seed if args.seed is not None else int(prep_cfg.get("random_state", 42))
    stratify = prep_cfg.get("stratify")

    prepared_dir = MleBenchAdapter.prepare_competition(
        competition=competition,
        dest_dir=dest_dir,
        source=source,
        from_zip=args.from_zip,
        from_raw=args.from_raw,
        force=args.force,
        env_file=args.env_file,
        root=root,
        public_subdir=public_subdir,
        private_subdir=private_subdir,
        ground_truth_file=gt_file,
        id_column=id_col,
        target_column=target_col,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
        metric=metric,
        direction=direction,
        medals=medals or None,
        description=task.description if task is not None else None,
    )
    print(f"Prepared MLE-bench dataset ({competition}): {prepared_dir}")

    if args.write_task:
        if not metric:
            raise ValueError("--write-task requires --metric (or an existing task YAML with a metric)")
        written = MleBenchAdapter.import_task(
            data_dir=prepared_dir,
            slug=competition,
            metric=metric,
            direction=direction,
            id_column=id_col,
            target_column=target_col,
            bronze=medals.get("bronze"),
            silver=medals.get("silver"),
            gold=medals.get("gold"),
            root=root,
        )
        print(f"Wrote MLE-bench task YAML: {written}")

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
        egg_mind_ref=args.egg_mind_ref,
    )
    built_tag = cmd[cmd.index("-t") + 1] if "-t" in cmd else args.image
    if args.dry_run:
        print("Dry-run docker build command:")
        print(" ".join(cmd))
    else:
        print(f"Built isolated Docker image: {built_tag}")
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
    p_db.add_argument(
        "--egg-mind-ref",
        default=None,
        help="Build the image from a specific `egg-mind` git branch, tag, or commit SHA (auto-tags image unless --image is set)",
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
    p_run.add_argument(
        "--compare-to",
        default=None,
        help="Compare completed run against a baseline run directory/result.json, or 'latest' for the most recent matching run",
    )
    p_run.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 if --compare-to detects a regression (pass/score/integrity/mypy/egg-mind status)",
    )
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
        help="One or more agent profile names or YAML paths",
    )
    p_ab.add_argument(
        "--egg-mind-refs",
        nargs="+",
        default=None,
        help="Compare multiple `egg-mind` git branches/commits on the selected profile(s), e.g. --profiles eggmind-spec --egg-mind-refs main feat/lean",
    )
    p_ab.add_argument(
        "--reuse-vanilla",
        action="store_true",
        help="Reuse the latest pinned/cached passing `vanilla` run when model and thinking match instead of re-running vanilla",
    )
    p_ab.add_argument(
        "--reuse-profile",
        action="extend",
        nargs="+",
        default=[],
        metavar="PROFILE",
        help="Profile name(s) allowed to reuse cached passing runs when model and thinking match",
    )
    p_ab.add_argument(
        "--baselines",
        default=None,
        help="Optional path to pinned baselines YAML (default: <runs-dir>/baselines.yaml)",
    )
    p_ab.add_argument(
        "--max-parallel",
        type=int,
        default=1,
        help="Maximum concurrent runs across the batch (default: 1, strictly sequential)",
    )
    _add_profile_override_args(p_ab)
    p_ab.set_defaults(func=_cmd_ab)

    # suite
    p_suite = sub.add_parser(
        "suite",
        help="Run a full multi-benchmark suite YAML (e.g. regression, full-ab) in one command with unified regression reporting",
    )
    p_suite.add_argument(
        "suite_name",
        help="Suite name under suites/ (e.g. regression, full-ab) or explicit suite YAML path",
    )
    p_suite.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Optional subset of task IDs from the suite to run",
    )
    p_suite.add_argument(
        "--skip-tasks",
        nargs="+",
        default=None,
        help="Optional task IDs in the suite to skip",
    )
    p_suite.add_argument(
        "--egg-mind-refs",
        nargs="+",
        default=None,
        help="Compare multiple `egg-mind` git refs across every task in the suite",
    )
    p_suite.add_argument(
        "--compare-to",
        default=None,
        help="Override suite baseline comparison ('latest', 'pinned', or 'none')",
    )
    p_suite.add_argument(
        "--reference-profile",
        default=None,
        help="Override suite read-only reference profile for side-by-side comparison (e.g. 'vanilla' or 'none')",
    )
    p_suite.add_argument(
        "--reuse-profile",
        action="extend",
        nargs="+",
        default=[],
        metavar="PROFILE",
        help="Additional profile name(s) allowed to reuse cached passing runs when model and thinking match",
    )
    p_suite.add_argument(
        "--no-cache",
        action="store_true",
        help="Force fresh execution of all suite jobs, ignoring reuse_profiles / cached runs",
    )
    p_suite.add_argument(
        "--baselines",
        default=None,
        help="Optional path to pinned baselines YAML (default: <runs-dir>/baselines.yaml)",
    )
    p_suite.add_argument(
        "--max-parallel",
        type=int,
        default=None,
        help="Override suite max concurrent outer runs (default from suite YAML, typically 1)",
    )
    p_suite.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort the remaining suite tasks immediately if a task raises an unhandled error (default: continue and report all)",
    )
    p_suite.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 at the end of the suite if any task regressed or errored",
    )
    _add_profile_override_args(p_suite)
    p_suite.set_defaults(func=_cmd_suite)

    # pin
    p_pin = sub.add_parser(
        "pin",
        help="Pin a completed benchmark run as the canonical baseline/reference in <runs-dir>/baselines.yaml",
    )
    p_pin.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="Run directory or result.json path to pin (omit or pass --list to view pinned runs)",
    )
    p_pin.add_argument("--list", action="store_true", help="List currently pinned baseline runs")
    p_pin.add_argument(
        "--unpin",
        nargs=2,
        metavar=("TASK", "PROFILE"),
        default=None,
        help="Remove a pinned baseline for TASK and PROFILE",
    )
    p_pin.add_argument("--runs-dir", type=Path, default=None, help="Runs root directory (default: <repo>/runs)")
    p_pin.add_argument(
        "--baselines",
        default=None,
        help="Optional explicit baselines YAML path (default: <runs-dir>/baselines.yaml)",
    )
    p_pin.set_defaults(func=_cmd_pin)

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

    # compare
    p_cmp = sub.add_parser(
        "compare",
        help="Compare a candidate run against a baseline run with regression detection and percentage deltas",
    )
    p_cmp.add_argument("baseline", help="Baseline run directory or result.json path")
    p_cmp.add_argument(
        "candidate",
        help="Candidate run directory, result.json path, or 'latest' for the newest matching run",
    )
    p_cmp.add_argument("--runs-dir", type=Path, default=None, help="Runs root used when candidate is 'latest'")
    p_cmp.add_argument("--out", default=None, help="Optional output directory or .md file path")
    p_cmp.add_argument("--json", action="store_true", help="Output structured delta JSON instead of Markdown")
    p_cmp.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 if any regression is detected",
    )
    p_cmp.set_defaults(func=_cmd_compare)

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

    # prepare-tb
    p_ptb = sub.add_parser(
        "prepare-tb",
        help="Sparse-fetch and cache a Terminal-Bench 2.0 / Harbor task directory into .cache/terminal-bench/<slug>",
    )
    p_ptb.add_argument(
        "target",
        help="Terminal-Bench task ID (e.g. terminal_bench/make-mips-interpreter), task YAML path, or upstream task slug",
    )
    p_ptb.add_argument(
        "--repo-url",
        default=None,
        help="Upstream Terminal-Bench git repository URL (default: https://github.com/laude-institute/terminal-bench-2.git)",
    )
    p_ptb.add_argument("--repo-ref", default=None, help="Git branch/tag/commit ref (default: main)")
    p_ptb.add_argument("--repo-subdir", default=None, help="Task subdirectory inside repo (default: task slug)")
    p_ptb.add_argument("--local-mirror", default=None, help="Optional local clone of terminal-bench-2")
    p_ptb.add_argument("--dest-dir", default=None, help="Optional destination cache directory")
    p_ptb.add_argument("--force", action="store_true", help="Re-fetch even if cached task directory exists")
    p_ptb.add_argument(
        "--write-task",
        action="store_true",
        help="Also write/update tasks/terminal_bench/<slug>.yaml pointing to the cached directory",
    )
    p_ptb.set_defaults(func=_cmd_prepare_tb)

    # prepare-mle
    p_pmle = sub.add_parser(
        "prepare-mle",
        help="Download/split and cache an MLE-bench competition into public/ and private/ directories",
    )
    p_pmle.add_argument(
        "target",
        help="MLE-bench task ID (e.g. mle_bench/spaceship-titanic), task YAML path, or Kaggle competition slug",
    )
    p_pmle.add_argument(
        "--source",
        choices=list(VALID_PREPARE_SOURCES),
        default=None,
        help="Data source backend: auto (mlebench -> kaggle, default), mlebench, kaggle, or synthetic",
    )
    p_pmle.add_argument(
        "--from-zip",
        default=None,
        help="Prepare from a locally downloaded Kaggle competition .zip archive (no Kaggle API key needed)",
    )
    p_pmle.add_argument(
        "--from-raw",
        default=None,
        help="Prepare from an extracted raw competition directory containing train.csv",
    )
    p_pmle.add_argument(
        "--data-dir",
        default=None,
        help="Destination directory for prepared public/ and private/ splits (default: task data_dir or .cache/mle-bench/<slug>)",
    )
    p_pmle.add_argument(
        "--env-file",
        default=None,
        help="Optional .env file containing KAGGLE_USERNAME / KAGGLE_KEY / KAGGLE_API_TOKEN",
    )
    p_pmle.add_argument("--test-size", type=float, default=None, help="Holdout split fraction (default: 0.2)")
    p_pmle.add_argument("--seed", type=int, default=None, help="Deterministic split seed (default: 42)")
    p_pmle.add_argument("--force", action="store_true", help="Re-prepare even if cached public/ and private/ already exist")
    p_pmle.add_argument(
        "--write-task",
        action="store_true",
        help="Also write/update tasks/mle_bench/<slug>.yaml pointing to the prepared dataset",
    )
    p_pmle.add_argument("--metric", default=None, help="Evaluation metric (e.g. accuracy, roc_auc, rmse)")
    p_pmle.add_argument("--direction", choices=["max", "min"], default=None, help="Optimization direction")
    p_pmle.add_argument("--id-col", default=None, help="ID column name (auto-detected if omitted)")
    p_pmle.add_argument("--target-col", default=None, help="Target column name (auto-detected if omitted)")
    p_pmle.add_argument("--bronze", type=float, default=None, help="Bronze medal threshold")
    p_pmle.add_argument("--silver", type=float, default=None, help="Silver medal threshold")
    p_pmle.add_argument("--gold", type=float, default=None, help="Gold medal threshold")
    p_pmle.set_defaults(func=_cmd_prepare_mle)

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
