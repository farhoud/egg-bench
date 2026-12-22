"""YAML configuration loading, path resolution, and validation for egg-bench."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import shutil
from typing import Any

import yaml

from egg_bench.models import AgentProfile, BenchmarkSuiteSpec, SuiteEntry, TaskSpec

VALID_SUITES = {"commit0", "terminal_bench", "mle_bench"}
VALID_LAUNCH_MODES = {"print", "rpc"}
VALID_USER_INPUT_POLICIES = {"auto", "cancel", "tty"}
VALID_RUNTIMES = {"host", "docker"}

_BRACE_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(:?-)([^{}]*))?\}")
_BARE_VAR_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([smhdw])", re.IGNORECASE)
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
_UNLIMITED_TOKENS = {"0", "none", "off", "unlimited", "infinite", "inf", "no"}
_PATH_ENV_SUFFIXES = ("_BIN", "_DIR", "_PATH", "_EXT", "_ROOT")
_SUBZERO_EXT_CANDIDATES = (
    Path("dist-pi-package/dist/pi-extension.js"),
    Path("spike-with-sigil/dist-pi-package/dist/pi-extension.js"),
    Path("dist/pi-extension.js"),
    Path("pi-extension.js"),
)


def parse_duration_sec(value: Any, *, field_name: str = "timeout_sec") -> int:
    """Parse seconds or human durations (`30s`, `45m`, `4h`, `3d`, `1d12h`, `0`, `none`, `unlimited`).

    Returns `0` for unlimited / disabled. Raises `ValueError` for negative or malformed values.
    """
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean, got {value!r}")
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(f"{field_name} must be >= 0 (0 = unlimited), got {value!r}")
        return int(round(value))

    text = str(value).strip()
    if not text:
        return 0
    low = text.lower()
    if low in _UNLIMITED_TOKENS:
        return 0

    try:
        num = float(text)
    except ValueError:
        num = None
    if num is not None:
        if num < 0:
            raise ValueError(f"{field_name} must be >= 0 (0 = unlimited), got {value!r}")
        return int(round(num))

    pos = 0
    total = 0.0
    matched = False
    for match in _DURATION_PART_RE.finditer(text):
        gap = text[pos:match.start()].strip()
        if gap:
            raise ValueError(
                f"Invalid {field_name} {value!r}; expected seconds, '0'/'none'/'unlimited', or e.g. '30m', '48h', '3d'"
            )
        amount = float(match.group(1))
        unit = match.group(2).lower()
        total += amount * _DURATION_UNITS[unit]
        pos = match.end()
        matched = True
    if not matched or text[pos:].strip():
        raise ValueError(
            f"Invalid {field_name} {value!r}; expected seconds, '0'/'none'/'unlimited', or e.g. '30m', '48h', '3d'"
        )
    return int(round(total))


def format_duration_limit(seconds: int) -> str:
    """Render a timeout setting cleanly for CLI listings (`unlimited` for 0)."""
    if seconds <= 0:
        return "unlimited"
    if seconds % 86400 == 0:
        return f"{seconds // 86400}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def repo_root() -> Path:
    """Resolve the egg-bench repository root directory."""
    env_root = os.environ.get("EGG_BENCH_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent.parent


def _looks_like_path(val: str) -> bool:
    return (
        "/" in val
        or "\\" in val
        or val.startswith((".", "~"))
    )


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def default_path_vars(root: Path | None = None) -> dict[str, str]:
    """Compute portable default paths relative to `egg-bench` (overridable via env vars)."""
    base = (root or repo_root()).resolve()
    parent = base.parent

    egg_mind_env = os.environ.get("EGG_MIND_DIR", "").strip()
    if egg_mind_env:
        egg_mind_dir = Path(egg_mind_env).expanduser()
        if not egg_mind_dir.is_absolute():
            egg_mind_dir = base / egg_mind_dir
        egg_mind_dir = egg_mind_dir.resolve()
    else:
        egg_mind_dir = (parent / "egg-mind").resolve()

    egg_mind_bin_env = os.environ.get("EGG_MIND_BIN", "").strip()
    sibling_bin = (egg_mind_dir / "target" / "release" / "egg_mind").resolve()
    which_bin = shutil.which("egg_mind")
    if egg_mind_bin_env:
        if _looks_like_path(egg_mind_bin_env):
            p = Path(egg_mind_bin_env).expanduser()
            egg_mind_bin = str((p if p.is_absolute() else base / p).resolve())
        else:
            egg_mind_bin = egg_mind_bin_env
    elif egg_mind_env or _safe_is_file(sibling_bin):
        egg_mind_bin = str(sibling_bin)
    elif which_bin:
        egg_mind_bin = str(Path(which_bin).resolve())
    else:
        egg_mind_bin = str(sibling_bin)

    subzero_env = os.environ.get("SUBZERO_DIR", "").strip()
    if subzero_env:
        subzero_dir = Path(subzero_env).expanduser()
        if not subzero_dir.is_absolute():
            subzero_dir = base / subzero_dir
        subzero_dir = subzero_dir.resolve()
    else:
        subzero_dir = (parent / "subzero").resolve()

    subzero_ext_env = os.environ.get("SUBZERO_EXT", "").strip()
    if subzero_ext_env:
        p = Path(subzero_ext_env).expanduser()
        subzero_ext = str((p if p.is_absolute() else base / p).resolve())
    else:
        found_ext: Path | None = None
        for rel_candidate in _SUBZERO_EXT_CANDIDATES:
            candidate_path = (subzero_dir / rel_candidate).resolve()
            if _safe_is_file(candidate_path):
                found_ext = candidate_path
                break
        subzero_ext = str(
            found_ext or (subzero_dir / _SUBZERO_EXT_CANDIDATES[0]).resolve()
        )

    mle_data_env = os.environ.get("MLE_BENCH_DATA_DIR", "").strip()
    if mle_data_env:
        p = Path(mle_data_env).expanduser()
        mle_data_dir = (p if p.is_absolute() else base / p).resolve()
    else:
        mle_data_dir = (base / ".cache" / "mle-bench").resolve()

    return {
        "EGG_BENCH_ROOT": str(base),
        "EGG_MIND_DIR": str(egg_mind_dir),
        "EGG_MIND_BIN": egg_mind_bin,
        "SUBZERO_DIR": str(subzero_dir),
        "SUBZERO_EXT": subzero_ext,
        "MLE_BENCH_DATA_DIR": str(mle_data_dir),
    }


def expand_template(val: str, extra_vars: dict[str, str] | None = None) -> str:
    """Expand POSIX `${VAR:-default}`, `${VAR-default}`, `${VAR}`, `$VAR`, and `~`."""
    vars_map = extra_vars or {}
    text = val

    for _ in range(5):
        changed = False

        def _replace_brace(match: re.Match[str]) -> str:
            nonlocal changed
            name, op, default = match.group(1), match.group(2), match.group(3)
            env_val = os.environ.get(name)
            extra_val = vars_map.get(name)

            if op == ":-":
                changed = True
                if env_val:
                    return env_val
                if extra_val:
                    return extra_val
                return default or ""
            if op == "-":
                changed = True
                if env_val is not None:
                    return env_val
                if extra_val is not None:
                    return extra_val
                return default or ""

            if env_val is not None:
                changed = True
                return env_val
            if extra_val is not None:
                changed = True
                return extra_val
            return match.group(0)

        new_text = _BRACE_VAR_RE.sub(_replace_brace, text)
        text = new_text
        if not changed:
            break

    def _replace_bare(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in os.environ:
            return os.environ[name]
        if name in vars_map:
            return vars_map[name]
        return match.group(0)

    text = _BARE_VAR_RE.sub(_replace_bare, text)
    return os.path.expanduser(text)


def resolve_path_value(
    val: str,
    base_dir: Path,
    extra_vars: dict[str, str] | None = None,
) -> str:
    """Expand template variables and resolve relative paths against `base_dir`."""
    expanded = expand_template(val, extra_vars).strip()
    if not expanded:
        return ""
    p = Path(expanded)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return str(p)


def portable_path(path: Path, root: Path | None = None) -> str:
    """Return a repo-relative POSIX path if `path` lies inside `root`, else resolved absolute path."""
    resolved = Path(path).expanduser().resolve()
    base = (root or repo_root()).resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_subzero_yaml(
    raw_subzero: Any,
    base_dir: Path,
    vars_map: dict[str, str],
) -> Any:
    if not isinstance(raw_subzero, dict):
        return raw_subzero
    cfg = copy.deepcopy(raw_subzero)
    skills = cfg.get("skills")
    if isinstance(skills, dict):
        resolved_skills: dict[str, Any] = {}
        for k, v in skills.items():
            if isinstance(v, str) and v.strip():
                expanded = expand_template(v.strip(), vars_map)
                if _looks_like_path(expanded):
                    resolved_skills[str(k)] = resolve_path_value(v.strip(), base_dir, vars_map)
                else:
                    resolved_skills[str(k)] = expanded
            else:
                resolved_skills[str(k)] = v
        cfg["skills"] = resolved_skills
    return cfg


def _expand_str(val: str, extra_vars: dict[str, str] | None = None) -> str:
    return expand_template(val, extra_vars)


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

    timeout_sec = parse_duration_sec(doc.get("timeout_sec", 0), field_name=f"timeout_sec in {candidate}")
    idle_timeout_sec = parse_duration_sec(
        doc.get("idle_timeout_sec", 0),
        field_name=f"idle_timeout_sec in {candidate}",
    )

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

    vars_map = default_path_vars(base)
    extensions = [
        resolve_path_value(str(p), base, vars_map)
        for p in (doc.get("extensions") or [])
        if str(p).strip()
    ]
    env: dict[str, str] = {}
    for k, v in (doc.get("env") or {}).items():
        key = str(k)
        expanded_val = expand_template(str(v), vars_map)
        if key.endswith(_PATH_ENV_SUFFIXES) and expanded_val.strip() and _looks_like_path(expanded_val.strip()):
            env[key] = resolve_path_value(str(v), base, vars_map)
        else:
            env[key] = expanded_val
    extra_pi_args = [str(a) for a in (doc.get("extra_pi_args") or [])]
    subzero_yaml = _resolve_subzero_yaml(doc.get("subzero_yaml"), base, vars_map)

    user_input_policy = str(doc.get("user_input_policy", "auto")).strip().lower()
    if user_input_policy not in VALID_USER_INPUT_POLICIES:
        raise ValueError(
            f"Invalid user_input_policy '{user_input_policy}' in {candidate}; "
            f"expected one of {sorted(VALID_USER_INPUT_POLICIES)}"
        )

    max_auto_continues = int(doc.get("max_auto_continues", 5))
    if max_auto_continues < 0:
        raise ValueError(f"max_auto_continues must be >= 0 in {candidate}")

    if "exclude_tools" in doc:
        exclude_tools = [str(t).strip() for t in (doc.get("exclude_tools") or []) if str(t).strip()]
    else:
        exclude_tools = ["ask_user*"]

    autonomous_directive = bool(doc.get("autonomous_directive", True))

    runtime = str(doc.get("runtime", "host")).strip().lower()
    if runtime not in VALID_RUNTIMES:
        raise ValueError(
            f"Invalid runtime '{runtime}' in {candidate}; expected one of {sorted(VALID_RUNTIMES)}"
        )
    docker_image = str(doc.get("docker_image", "egg-bench-agent:latest")).strip() or "egg-bench-agent:latest"
    raw_net = doc.get("docker_network")
    docker_network = str(raw_net).strip() if raw_net is not None and str(raw_net).strip() else None
    raw_env_file = doc.get("env_file")
    env_file = (
        resolve_path_value(str(raw_env_file).strip(), base, vars_map)
        if isinstance(raw_env_file, str) and raw_env_file.strip()
        else None
    )
    raw_docker_env = doc.get("docker_env") or {}
    if not isinstance(raw_docker_env, dict):
        raise ValueError(f"docker_env must be a mapping in {candidate}")
    docker_env = {str(k): expand_template(str(v), vars_map) for k, v in raw_docker_env.items()}

    return AgentProfile(
        name=name,
        description=str(doc.get("description", "")).strip(),
        model=str(doc.get("model", "qoherent/big-moe")).strip(),
        thinking=str(doc.get("thinking", "high")).strip(),
        launch_mode=launch_mode,
        no_extensions=bool(doc.get("no_extensions", False)),
        no_mcp=bool(doc.get("no_mcp", True)),
        extensions=extensions,
        timeout_sec=timeout_sec,
        idle_timeout_sec=idle_timeout_sec,
        extra_pi_args=extra_pi_args,
        env=env,
        model_parallel=model_parallel,
        worker_parallel=worker_parallel,
        user_input_policy=user_input_policy,
        max_auto_continues=max_auto_continues,
        exclude_tools=exclude_tools,
        autonomous_directive=autonomous_directive,
        runtime=runtime,
        docker_image=docker_image,
        docker_network=docker_network,
        env_file=env_file,
        docker_env=docker_env,
        subzero_yaml=subzero_yaml,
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

    timeout_sec = parse_duration_sec(doc.get("timeout_sec", 0), field_name=f"timeout_sec in {candidate}")

    # Expand ~/${VAR:-default} and resolve relative paths on common path fields
    vars_map = default_path_vars(base)
    expanded: dict[str, Any] = dict(doc)
    for path_key in ("local_mirror", "task_dir", "data_dir"):
        val = expanded.get(path_key)
        if isinstance(val, str) and val.strip():
            expanded[path_key] = resolve_path_value(val.strip(), base, vars_map)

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


def load_suite(name_or_path: str, root: Path | None = None) -> BenchmarkSuiteSpec:
    """Load a BenchmarkSuiteSpec by short name (`regression`) or explicit YAML path."""
    base = root or repo_root()
    candidate = Path(name_or_path).expanduser()
    if not candidate.exists():
        candidate = base / "suites" / f"{name_or_path}.yaml"
    if not candidate.exists():
        candidate = base / "suites" / name_or_path
    if not candidate.exists():
        raise FileNotFoundError(f"Benchmark suite not found: {name_or_path}")

    doc = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"Suite YAML must be a mapping: {candidate}")

    name = str(doc.get("name") or candidate.stem).strip()
    raw_entries = doc.get("entries") or []
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError(f"Suite YAML must define a non-empty 'entries' list: {candidate}")

    entries: list[SuiteEntry] = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ValueError(f"Suite entry #{idx} in {candidate} must be a mapping")
        task_id = str(item.get("task") or "").strip()
        if not task_id:
            raise ValueError(f"Suite entry #{idx} in {candidate} is missing 'task'")
        raw_profs = item.get("profiles")
        if raw_profs is None and item.get("profile"):
            raw_profs = [item["profile"]]
        if not isinstance(raw_profs, list) or not raw_profs:
            raise ValueError(f"Suite entry #{idx} ({task_id}) in {candidate} must define 'profiles' or 'profile'")
        profs = [str(p).strip() for p in raw_profs if str(p).strip()]
        if not profs:
            raise ValueError(f"Suite entry #{idx} ({task_id}) in {candidate} has empty profiles")
        entries.append(SuiteEntry(task=task_id, profiles=profs))

    max_parallel = int(doc.get("max_parallel", 1))
    if max_parallel < 1:
        raise ValueError(f"max_parallel must be >= 1 in {candidate}")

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

    raw_cmp = doc.get("compare_to")
    compare_to = str(raw_cmp).strip() if raw_cmp is not None and str(raw_cmp).strip() else None

    raw_ref_prof = doc.get("reference_profile")
    reference_profile = (
        str(raw_ref_prof).strip() if raw_ref_prof is not None and str(raw_ref_prof).strip() else None
    )

    raw_reuse = doc.get("reuse_profiles") or []
    if isinstance(raw_reuse, str):
        raw_reuse = [raw_reuse]
    if not isinstance(raw_reuse, list):
        raise ValueError(f"reuse_profiles must be a list of profile names in {candidate}")
    reuse_profiles = [str(p).strip() for p in raw_reuse if str(p).strip()]

    return BenchmarkSuiteSpec(
        name=name,
        description=str(doc.get("description", "")).strip(),
        entries=entries,
        compare_to=compare_to,
        reference_profile=reference_profile,
        reuse_profiles=reuse_profiles,
        max_parallel=max_parallel,
        model_parallel=model_parallel,
        worker_parallel=worker_parallel,
        source_path=str(candidate.resolve()),
    )


def list_suites(root: Path | None = None) -> list[BenchmarkSuiteSpec]:
    base = root or repo_root()
    suites_dir = base / "suites"
    if not suites_dir.exists():
        return []
    return [load_suite(str(p), root=base) for p in sorted(suites_dir.glob("*.yaml"))]
