"""YAML configuration loading, path resolution, and validation for egg-bench."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from egg_bench.models import AgentProfile, TaskSpec

VALID_SUITES = {"commit0", "terminal_bench", "mle_bench"}
VALID_LAUNCH_MODES = {"print", "rpc"}


def repo_root() -> Path:
    """Resolve the egg-bench repository root directory."""
    env_root = os.environ.get("EGG_BENCH_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent.parent


def _expand_str(val: str) -> str:
    return os.path.expandvars(os.path.expanduser(val))


def load_profile(name_or_path: str, root: Path | None = None) -> AgentProfile:
    """Load an AgentProfile by short name (`vanilla`) or explicit YAML path."""
    base = root or repo_root()
    candidate = Path(name_or_path).expanduser()
    if not candidate.exists():
        candidate = base / "profiles" / f"{name_or_path}.yaml"
    if not candidate.exists():
        candidate = base / "profiles" / name_or_path
    if not candidate.exists():
        raise FileNotFoundError(f"Agent profile not found: {name_or_path}")

    doc = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"Profile YAML must be a mapping: {candidate}")

    name = str(doc.get("name") or candidate.stem).strip()
    launch_mode = str(doc.get("launch_mode", "print")).strip().lower()
    if launch_mode not in VALID_LAUNCH_MODES:
        raise ValueError(f"Invalid launch_mode '{launch_mode}' in {candidate}; expected one of {sorted(VALID_LAUNCH_MODES)}")

    timeout_sec = int(doc.get("timeout_sec", 14400))
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0 in {candidate}")

    worker_parallel = doc.get("worker_parallel")
    if worker_parallel is not None:
        worker_parallel = int(worker_parallel)
        if worker_parallel < 1:
            raise ValueError(f"worker_parallel must be >= 1 in {candidate}")

    raw_mp = doc.get("model_parallel") or {}
    if not isinstance(raw_mp, dict):
        raise ValueError(f"model_parallel must be a mapping in {candidate}")
    model_parallel: dict[str, int] = {}
    for k, v in raw_mp.items():
        iv = int(v)
        if iv < 1:
            raise ValueError(f"model_parallel[{k!r}] must be >= 1 in {candidate}")
        model_parallel[str(k)] = iv

    extensions = [_expand_str(str(p)) for p in (doc.get("extensions") or [])]
    env = {str(k): _expand_str(str(v)) for k, v in (doc.get("env") or {}).items()}
    extra_pi_args = [str(a) for a in (doc.get("extra_pi_args") or [])]

    return AgentProfile(
        name=name,
        description=str(doc.get("description", "")).strip(),
        model=str(doc.get("model", "qoherent/big-long-context")).strip(),
        thinking=str(doc.get("thinking", "high")).strip(),
        launch_mode=launch_mode,
        no_extensions=bool(doc.get("no_extensions", False)),
        no_mcp=bool(doc.get("no_mcp", True)),
        extensions=extensions,
        timeout_sec=timeout_sec,
        extra_pi_args=extra_pi_args,
        env=env,
        model_parallel=model_parallel,
        worker_parallel=worker_parallel,
        subzero_yaml=doc.get("subzero_yaml"),
        prompt_prefix=str(doc.get("prompt_prefix", "")).strip(),
        source_path=str(candidate.resolve()),
    )


def load_task(id_or_path: str, root: Path | None = None) -> TaskSpec:
    """Load a TaskSpec by `suite/task` ID (e.g. `commit0/minitorch`) or YAML path."""
    base = root or repo_root()
    candidate = Path(id_or_path).expanduser()
    if not candidate.exists():
        candidate = base / "tasks" / f"{id_or_path}.yaml"
    if not candidate.exists():
        candidate = base / "tasks" / id_or_path
    if not candidate.exists():
        raise FileNotFoundError(f"Benchmark task not found: {id_or_path}")

    doc = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"Task YAML must be a mapping: {candidate}")

    suite = str(doc.get("suite") or candidate.parent.name).strip()
    if suite not in VALID_SUITES:
        raise ValueError(f"Invalid suite '{suite}' in {candidate}; expected one of {sorted(VALID_SUITES)}")

    task_id = str(doc.get("id") or f"{suite}/{candidate.stem}").strip()
    prompt = str(doc.get("prompt", "")).strip()
    if not prompt:
        raise ValueError(f"Task YAML missing non-empty 'prompt': {candidate}")

    timeout_sec = int(doc.get("timeout_sec", 14400))
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0 in {candidate}")

    # Expand ~/$VARS on common path fields in raw dict
    expanded: dict[str, Any] = dict(doc)
    for path_key in ("local_mirror", "task_dir", "data_dir"):
        val = expanded.get(path_key)
        if isinstance(val, str) and val.strip():
            expanded[path_key] = _expand_str(val.strip())

    return TaskSpec(
        id=task_id,
        suite=suite,
        description=str(doc.get("description", "")).strip(),
        prompt=prompt,
        timeout_sec=timeout_sec,
        raw=expanded,
        source_path=str(candidate.resolve()),
    )


def list_profiles(root: Path | None = None) -> list[AgentProfile]:
    base = root or repo_root()
    prof_dir = base / "profiles"
    if not prof_dir.exists():
        return []
    return [load_profile(str(p), root=base) for p in sorted(prof_dir.glob("*.yaml"))]


def list_tasks(root: Path | None = None, suite: str | None = None) -> list[TaskSpec]:
    base = root or repo_root()
    tasks_dir = base / "tasks"
    if not tasks_dir.exists():
        return []
    out: list[TaskSpec] = []
    for p in sorted(tasks_dir.rglob("*.yaml")):
        spec = load_task(str(p), root=base)
        if suite is None or spec.suite == suite:
            out.append(spec)
    return out
