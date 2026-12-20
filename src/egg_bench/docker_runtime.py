"""Dockerized isolated Pi runtime, `.env` credential loading, and image build automation."""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
from urllib.parse import urlparse, urlunparse

from egg_bench.config import default_path_vars, repo_root
from egg_bench.models import AgentProfile, TaskSpec

DEFAULT_DOCKER_IMAGE = "egg-bench-agent:latest"
DEFAULT_PI_NPM_PACKAGE = "@earendil-works/pi-coding-agent@1.5.2"
DEFAULT_REGGIELLM_BASE = "http://qdash"

CONTAINER_WORKSPACE = "/workspace"
CONTAINER_SESSIONS = "/sessions"
CONTAINER_PI_AGENT = "/pi-agent"
CONTAINER_EGG_MIND_DIR = "/opt/egg-mind"
CONTAINER_EGG_MIND_BIN = "/usr/local/bin/egg_mind"
CONTAINER_SUBZERO_EXT = "/opt/subzero/dist-pi-package/dist/pi-extension.js"
CONTAINER_REGGIELLM_DIR = "/opt/reggiellm-pi"
UV_CACHE_VOLUME = "egg-bench-uv-cache"

_CONTAINER_SLUG_RE = re.compile(r"[^a-zA-Z0-9_.-]+")

# Allowlisted provider & reggiellm env vars forwarded by name (never logged as KEY=secret).
FORWARDED_ENV_KEYS: tuple[str, ...] = (
    "QOHERENT_API_KEY",
    "QOHERENT_USER",
    "QOHERENT_BASE_URL",
    "QOHERENT_MODELS",
    "REGGIELLM_INSTALL_URL",
    "REGGIELLM_PI_NO_OUTAGE_PROMPT",
    "REGGIELLM_PI_NO_UPDATE_CHECK",
    "REGGIELLM_LENS_TRACE",
    "REGGIELLM_LENS_KEY",
    "REGGIELLM_LENS_ENDPOINT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_OAUTH_TOKEN",
    "OPENAI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "XAI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "MOONSHOT_API_KEY",
    "KIMI_API_KEY",
    "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY",
    "CEREBRAS_API_KEY",
    "NVIDIA_API_KEY",
)

_SECRET_KEY_TOKENS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH")


def _is_secret_env_name(name: str) -> bool:
    upper = name.upper()
    return any(tok in upper for tok in _SECRET_KEY_TOKENS)


def parse_dotenv_text(text: str) -> dict[str, str]:
    """Parse standard `.env` syntax (comments, blank lines, optional `export`, quotes)."""
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        parsed[key] = val
    return parsed


def load_dotenv(
    env_file: Path | str | None = None,
    root: Path | None = None,
) -> dict[str, str]:
    """Load key/value pairs from an explicit `.env` file or `<repo_root>/.env` if present."""
    if env_file is not None and str(env_file).strip():
        target = Path(str(env_file)).expanduser()
        if not target.is_absolute():
            target = ((root or repo_root()) / target).resolve()
        if not target.is_file():
            raise FileNotFoundError(f".env file not found: {target}")
        data = parse_dotenv_text(target.read_text(encoding="utf-8"))
    else:
        default_path = (root or repo_root()) / ".env"
        if default_path.is_file():
            data = parse_dotenv_text(default_path.read_text(encoding="utf-8"))
        else:
            data = {}

    # Ergonomic alias: REGGIELLM_API_KEY -> QOHERENT_API_KEY
    if not data.get("QOHERENT_API_KEY") and data.get("REGGIELLM_API_KEY"):
        data["QOHERENT_API_KEY"] = data["REGGIELLM_API_KEY"]
    return data


def resolve_runtime_env(
    profile: AgentProfile,
    env_file: Path | str | None = None,
    root: Path | None = None,
    extra_env: dict[str, str] | None = None,
    require_key: bool = True,
) -> tuple[dict[str, str], list[str]]:
    """Resolve runtime env values from host env, `.env`, profile.env, and CLI overrides.

    Returns `(env_values, forwarded_keys)` where `env_values` contains only resolved keys
    needed for execution and `forwarded_keys` lists the variable names to forward into Docker
    via `-e KEY` (so secrets never appear in command-line logs or `result.json`).
    """
    dotenv_vars = load_dotenv(env_file=env_file or profile.env_file, root=root)
    resolved: dict[str, str] = {}

    # 1. Host ambient allowlisted vars
    for key in FORWARDED_ENV_KEYS:
        val = os.environ.get(key, "").strip()
        if val:
            resolved[key] = val
    if not resolved.get("QOHERENT_API_KEY"):
        alias = os.environ.get("REGGIELLM_API_KEY", "").strip()
        if alias:
            resolved["QOHERENT_API_KEY"] = alias

    # 2. `.env` values override ambient shell when non-empty
    for key, val in dotenv_vars.items():
        if key == "REGGIELLM_API_KEY":
            if val and not dotenv_vars.get("QOHERENT_API_KEY"):
                resolved["QOHERENT_API_KEY"] = val
            continue
        if val:
            resolved[key] = val

    # 3. Profile-specific env & docker_env overrides
    for key, val in (profile.env or {}).items():
        resolved[str(key)] = str(val)
    for key, val in (profile.docker_env or {}).items():
        resolved[str(key)] = str(val)
    for key, val in (extra_env or {}).items():
        resolved[str(key)] = str(val)

    # Always disable interactive outage prompts & background auto-update checks during benchmarks
    resolved.setdefault("REGGIELLM_PI_NO_OUTAGE_PROMPT", "1")
    resolved.setdefault("REGGIELLM_PI_NO_UPDATE_CHECK", "1")

    if require_key and profile.model.strip().lower().startswith("qoherent/"):
        if not resolved.get("QOHERENT_API_KEY", "").strip():
            raise ValueError(
                f"Missing QOHERENT_API_KEY (ReggiLLM key) for model '{profile.model}'. "
                "Copy .env.example to .env and set QOHERENT_API_KEY=<your-key> (or pass --env-file)."
            )

    forwarded_keys = sorted(k for k, v in resolved.items() if v != "")
    return resolved, forwarded_keys


def _detect_local_reggiellm_dir() -> Path | None:
    env_dir = os.environ.get("REGGIELLM_PI_DIR", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(Path.home() / ".pi" / "reggiellm-pi")
    for cand in candidates:
        if (cand / "package.json").is_file():
            return cand.resolve()
    return None


def prepare_isolated_pi_agent_dir(
    pi_agent_dir: Path,
    profile: AgentProfile,
    runtime: str,
    include_reggiellm: bool = True,
) -> Path:
    """Create a fresh, sterile per-run `PI_CODING_AGENT_DIR` completely separate from host `~/.pi/agent`.

    Never copies personal `settings.json`, `auth.json`, `mcp.json`, `sessions/`, `skills/`,
    or unrelated extensions (`compound-engineering-plugin`, `pi-ask-user`, `sigil-v2`, etc.).
    """
    del profile
    pi_agent_dir = Path(pi_agent_dir).expanduser().resolve()
    pi_agent_dir.mkdir(parents=True, exist_ok=True)

    packages: list[str] = []
    if include_reggiellm:
        if runtime == "docker":
            packages.append(CONTAINER_REGGIELLM_DIR)
        else:
            local_reggie = _detect_local_reggiellm_dir()
            if local_reggie is not None:
                packages.append(str(local_reggie))

    settings = {
        "packages": packages,
        "enableInstallTelemetry": False,
        "retry": {
            "maxRetries": 8,
            "baseDelayMs": 5000,
            "maxAgentDelayMs": 60000,
        },
    }
    (pi_agent_dir / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n",
        encoding="utf-8",
    )
    return pi_agent_dir


def _map_extension_to_container(ext_path: str) -> str:
    norm = ext_path.replace("\\", "/")
    if "egg-mind" in norm and norm.endswith("index.mjs"):
        return f"{CONTAINER_EGG_MIND_DIR}/extensions/pi/index.mjs"
    if "subzero" in norm or norm.endswith("pi-extension.js"):
        return CONTAINER_SUBZERO_EXT
    return ext_path


def _map_skill_to_container(skill_name: str, skill_val: str) -> str:
    norm = skill_val.replace("\\", "/").rstrip("/")
    basename = Path(norm).name if "/" in norm else skill_name
    if basename.startswith("egg-mind-") or "egg-mind" in norm:
        return f"{CONTAINER_EGG_MIND_DIR}/skills/{basename}"
    return skill_val


def dockerize_profile(profile: AgentProfile) -> AgentProfile:
    """Return a copy of `profile` with host paths mapped to in-container `/opt/...` paths."""
    updated = copy.deepcopy(profile)
    updated.extensions = [_map_extension_to_container(ext) for ext in (updated.extensions or [])]

    env = dict(updated.env or {})
    if "EGG_MIND_BIN" in env or updated.subzero_yaml is not None:
        env["EGG_MIND_BIN"] = CONTAINER_EGG_MIND_BIN
    updated.env = env

    if isinstance(updated.subzero_yaml, dict):
        sz = copy.deepcopy(updated.subzero_yaml)
        skills = sz.get("skills")
        if isinstance(skills, dict):
            sz["skills"] = {
                str(k): _map_skill_to_container(str(k), str(v))
                for k, v in skills.items()
            }
        updated.subzero_yaml = sz

    return updated


def _uses_egg_mind(profile: AgentProfile) -> bool:
    if profile.subzero_yaml is not None:
        return True
    return any("egg-mind" in ext.replace("\\", "/") for ext in (profile.extensions or []))


_DEFAULT_DOCKER_LOOKUP_HOSTS: tuple[str, ...] = ("reggiellm", "qdash", "mahdash")


def resolve_docker_extra_hosts(runtime_env: dict[str, str] | None = None) -> list[str]:
    """Resolve fleet short hostnames (e.g. `reggiellm`, `qdash`) via host DNS into `--add-host` flags.

    Docker Desktop on macOS does not always inherit corporate/LAN DNS search domains
    (e.g. `*.qoherent.internal`). Resolving on the host at launch time keeps images and configs
    100% free of hardcoded IPs while letting containers reach internal gateways cleanly.
    """
    candidates: list[str] = list(_DEFAULT_DOCKER_LOOKUP_HOSTS)
    env_map = runtime_env or {}
    for url_key in ("QOHERENT_BASE_URL", "REGGIELLM_INSTALL_URL"):
        raw_url = env_map.get(url_key) or os.environ.get(url_key, "")
        if raw_url:
            host = (urlparse(raw_url).hostname or "").strip()
            if host and host not in candidates:
                candidates.append(host)

    flags: list[str] = []
    seen: set[str] = set()
    for host in candidates:
        low = host.lower()
        if low in seen or low in {"localhost", "host.docker.internal"}:
            continue
        if re.match(r"^\d+(?:\.\d+){3}$", low) or ":" in low:
            continue
        try:
            ip = socket.gethostbyname(host)
        except OSError:
            continue
        if ip and not ip.startswith("127."):
            seen.add(low)
            flags.append(f"--add-host={host}:{ip}")
    return flags


def docker_user_args(platform: str | None = None) -> list[str]:
    """Return `--user UID:GID` args on native Linux so bind mounts never become root-owned.

    On macOS Docker Desktop, VirtioFS maps container root writes to the host user automatically.
    On native Linux, running a container as root leaves root-owned files in `runs/<id>/workspace`,
    `sessions`, and `pi-agent`, breaking host grading and cleanup. Running with the host's
    UID/GID plus a writable `HOME=/tmp/bench-home` keeps every artifact owned by the host user.
    """
    plat = (platform or sys.platform).lower()
    if not plat.startswith("linux"):
        return []
    getuid = getattr(os, "getuid", None)
    getgid = getattr(os, "getgid", None)
    if getuid is None or getgid is None:
        return []
    uid, gid = int(getuid()), int(getgid())
    if uid == 0:
        return []
    return ["--user", f"{uid}:{gid}", "-e", "HOME=/tmp/bench-home"]


def rewrite_loopback_url_for_docker(url: str, docker_network: str | None = None) -> str:
    """Rewrite `localhost` / `127.0.0.1` URLs to `host.docker.internal` in bridge-networked Docker."""
    if not url or (docker_network and docker_network.strip().lower() == "host"):
        return url
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in {"localhost", "127.0.0.1"}:
        return url
    netloc = "host.docker.internal"
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    if parsed.username:
        auth = parsed.username
        if parsed.password:
            auth = f"{auth}:{parsed.password}"
        netloc = f"{auth}@{netloc}"
    return urlunparse(parsed._replace(netloc=netloc))


def _make_container_name(run_id: str) -> str:
    slug = _CONTAINER_SLUG_RE.sub("-", run_id).strip("-.")
    return f"egg-bench-{slug}"[:63]


def build_docker_pi_command(
    profile: AgentProfile,
    task: TaskSpec,
    run_id: str,
    workspace_dir: Path,
    session_dir: Path,
    pi_agent_dir: Path,
    prompt: str,
    docker_venv_dir: Path | None = None,
    runtime_env: dict[str, str] | None = None,
    forwarded_keys: list[str] | None = None,
) -> tuple[list[str], dict[str, str], str]:
    """Construct the `docker run` command + subprocess env for an isolated Pi benchmark run.

    Secrets (such as `QOHERENT_API_KEY`) are forwarded by variable name (`-e QOHERENT_API_KEY`)
    and passed exclusively via `subprocess_env`, so they never appear in `command` or `result.json`.
    """
    container_profile = dockerize_profile(profile)
    container_name = _make_container_name(run_id)
    image = (container_profile.docker_image or DEFAULT_DOCKER_IMAGE).strip()

    sub_env = dict(os.environ)
    effective_runtime_env = dict(runtime_env or {})
    net_mode = (container_profile.docker_network or "").strip()
    if "QOHERENT_BASE_URL" in effective_runtime_env:
        effective_runtime_env["QOHERENT_BASE_URL"] = rewrite_loopback_url_for_docker(
            effective_runtime_env["QOHERENT_BASE_URL"],
            docker_network=net_mode,
        )
    for k, v in effective_runtime_env.items():
        sub_env[str(k)] = str(v)

    use_host_network = net_mode.lower() == "host"
    host_mapping_flags = (
        []
        if use_host_network
        else [
            "--add-host=host.docker.internal:host-gateway",
            *resolve_docker_extra_hosts(effective_runtime_env),
        ]
    )

    docker_cmd: list[str] = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        container_name,
        *docker_user_args(),
        *host_mapping_flags,
        "-w",
        CONTAINER_WORKSPACE,
        "-v",
        f"{Path(workspace_dir).resolve()}:{CONTAINER_WORKSPACE}",
        "-v",
        f"{Path(session_dir).resolve()}:{CONTAINER_SESSIONS}",
        "-v",
        f"{Path(pi_agent_dir).resolve()}:{CONTAINER_PI_AGENT}",
    ]

    if net_mode:
        docker_cmd.extend(["--network", net_mode])

    # Native Linux Python `.venv` overlay so host macOS venvs never collide with Linux containers
    task_deps = [str(d).strip() for d in (task.raw.get("dependencies") or []) if str(d).strip()]
    needs_venv = bool(task_deps) or task.suite in {"commit0", "mle_bench"}
    if needs_venv and docker_venv_dir is not None:
        venv_path = Path(docker_venv_dir).resolve()
        venv_path.mkdir(parents=True, exist_ok=True)
        docker_cmd.extend(
            [
                "-v",
                f"{venv_path}:{CONTAINER_WORKSPACE}/.venv",
                "-v",
                f"{UV_CACHE_VOLUME}:/cache/uv",
                "-e",
                "EGG_BENCH_BOOTSTRAP_VENV=1",
                "-e",
                f"EGG_BENCH_PYTHON_VERSION={task.raw.get('python_version') or '3.12'}",
            ]
        )
        if task_deps:
            docker_cmd.extend(["-e", f"EGG_BENCH_DEPS={' '.join(task_deps)}"])

    # Fixed non-secret in-container runtime env (strictly hide egg-mind/subzero from vanilla arms)
    uses_egg = _uses_egg_mind(container_profile)
    fixed_env: dict[str, str] = {
        "PI_CODING_AGENT_DIR": CONTAINER_PI_AGENT,
        "REGGIELLM_PI_NO_OUTAGE_PROMPT": "1",
        "REGGIELLM_PI_NO_UPDATE_CHECK": "1",
        "PI_TELEMETRY": "0",
    }
    if uses_egg:
        fixed_env["EGG_MIND_DIR"] = CONTAINER_EGG_MIND_DIR
        fixed_env["EGG_MIND_BIN"] = CONTAINER_EGG_MIND_BIN
        fixed_env["SUBZERO_EXT"] = CONTAINER_SUBZERO_EXT
    else:
        fixed_env["EGG_BENCH_ISOLATE_VANILLA"] = "1"
        # Mask egg-mind, subzero, and global subzero config so vanilla cannot discover or invoke them via bash
        docker_cmd.extend(
            [
                "--tmpfs",
                f"{CONTAINER_EGG_MIND_DIR}:ro,size=1m",
                "--tmpfs",
                "/opt/subzero:ro,size=1m",
                "--tmpfs",
                "/etc/egg-bench:ro,size=1m",
            ]
        )
    for k, v in fixed_env.items():
        docker_cmd.extend(["-e", f"{k}={v}"])

    # Forward runtime env variables cleanly (by name for secrets so they never leak into CLI args)
    seen_keys = set(fixed_env.keys())
    for k in (forwarded_keys or []):
        if k in seen_keys:
            continue
        seen_keys.add(k)
        val = effective_runtime_env.get(k, sub_env.get(k, ""))
        if not val:
            continue
        if _is_secret_env_name(k):
            docker_cmd.extend(["-e", k])
        else:
            docker_cmd.extend(["-e", f"{k}={val}"])

    docker_cmd.append(image)

    # Inner `pi` command (uses container paths exclusively)
    pi_cmd: list[str] = ["pi", "--session-dir", CONTAINER_SESSIONS]
    if container_profile.model and container_profile.model.strip():
        pi_cmd.extend(["--model", container_profile.model.strip()])
    if container_profile.thinking and container_profile.thinking.strip():
        pi_cmd.extend(["--thinking", container_profile.thinking.strip()])
    if container_profile.no_mcp:
        pi_cmd.append("--no-mcp")
    if container_profile.no_extensions:
        pi_cmd.append("--no-extensions")
    for ext in container_profile.extensions:
        pi_cmd.extend(["-e", ext])

    if _uses_egg_mind(container_profile):
        pi_cmd.extend(["--skill", f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-coordinator"])
    else:
        pi_cmd.append("--no-skills")

    if container_profile.exclude_tools:
        patterns = [t.strip() for t in container_profile.exclude_tools if t and t.strip()]
        if patterns:
            pi_cmd.extend(["--exclude-tools", ",".join(patterns)])
    if container_profile.extra_pi_args:
        pi_cmd.extend(container_profile.extra_pi_args)

    mode = (container_profile.launch_mode or "rpc").strip().lower()
    if mode == "rpc":
        pi_cmd.extend(["--mode", "rpc"])
    else:
        pi_cmd.extend(["-p", prompt])

    docker_cmd.extend(pi_cmd)
    return docker_cmd, sub_env, container_name


def force_remove_container(container_name: str) -> None:
    """Best-effort `docker rm -f` cleanup after timeouts or interrupts."""
    if not container_name:
        return
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        pass


def resolve_egg_mind_git_ref(egg_mind_dir: Path, ref: str | None = None) -> dict[str, Any]:
    """Resolve an `egg-mind` git ref (or current HEAD) to commit SHA, branch/ref, and dirty flag."""
    repo = Path(egg_mind_dir).expanduser().resolve()
    if not (repo / ".git").exists():
        if ref:
            raise ValueError(f"--egg-mind-ref={ref!r} requires a git repository at {repo}")
        return {"ref": None, "sha": None, "short_sha": None, "dirty": False}

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    if ref is not None and ref.strip():
        clean_ref = ref.strip()
        proc = _git("rev-parse", "--verify", f"{clean_ref}^{{commit}}")
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise ValueError(f"Unknown egg-mind git ref {clean_ref!r} in {repo}: {err}")
        sha = proc.stdout.strip()
        return {
            "ref": clean_ref,
            "sha": sha,
            "short_sha": sha[:7],
            "dirty": False,
        }

    head_sha = _git("rev-parse", "HEAD").stdout.strip() or None
    head_branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() or None
    status_out = _git("status", "--porcelain").stdout.strip()
    return {
        "ref": head_branch,
        "sha": head_sha,
        "short_sha": head_sha[:7] if head_sha else None,
        "dirty": bool(status_out),
    }


def resolve_subzero_git_info(subzero_pkg_dir: Path) -> dict[str, Any]:
    """Best-effort git ref/SHA/dirty lookup for the subzero checkout owning `subzero_pkg_dir`."""
    candidates = [subzero_pkg_dir.resolve(), subzero_pkg_dir.resolve().parent]
    repo: Path | None = None
    for cand in candidates:
        if (cand / ".git").exists():
            repo = cand
            break
    if repo is None:
        return {"ref": None, "sha": None, "short_sha": None, "dirty": False}

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    sha_proc = _git("rev-parse", "HEAD")
    if sha_proc.returncode != 0:
        return {"ref": None, "sha": None, "short_sha": None, "dirty": False}
    sha = sha_proc.stdout.strip() or None
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() or None
    dirty = bool(_git("status", "--porcelain").stdout.strip())
    return {
        "ref": branch,
        "sha": sha,
        "short_sha": sha[:7] if sha else None,
        "dirty": dirty,
    }


def egg_mind_image_tag(
    ref: str,
    sha: str,
    *,
    subzero_sha: str | None = None,
    base_repo: str = "egg-bench-agent",
) -> str:
    """Build a deterministic, valid Docker image tag for `egg-mind` ref + SHA (and optional subzero SHA)."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", ref.strip()).strip("-.")
    if not slug:
        slug = "ref"
    slug = slug[:40].rstrip("-.")
    short = re.sub(r"[^a-fA-F0-9]+", "", sha)[:7] or "unknown"
    sz_short = re.sub(r"[^a-fA-F0-9]+", "", subzero_sha or "")[:7]
    if sz_short:
        return f"{base_repo}:eggmind-{slug}-{short}-sz-{sz_short}"
    return f"{base_repo}:eggmind-{slug}-{short}"


def export_egg_mind_ref(egg_mind_dir: Path, sha: str, dest_dir: Path) -> Path:
    """Export an exact `egg-mind` commit via `git archive` without mutating the source checkout."""
    repo = Path(egg_mind_dir).expanduser().resolve()
    dest = Path(dest_dir).expanduser().resolve()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", sha],
        capture_output=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git archive failed for {sha} in {repo}: {err}")

    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)
    return dest


def docker_image_exists(image: str) -> bool:
    """Return True if a local Docker image tag exists."""
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0
    except (FileNotFoundError, subprocess.SubprocessError):
        return False


def ensure_egg_mind_ref_image(
    ref: str,
    *,
    root: Path | None = None,
    dry_run: bool = False,
    force_rebuild: bool = False,
    pi_package: str = DEFAULT_PI_NPM_PACKAGE,
    reggiellm_base: str = DEFAULT_REGGIELLM_BASE,
    reggiellm_dir: Path | None = None,
    use_local_reggiellm: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Resolve `egg-mind` ref to a deterministic Docker image tag, building it if absent."""
    base = (root or repo_root()).resolve()
    vars_map = default_path_vars(base)
    egg_mind_dir = Path(vars_map["EGG_MIND_DIR"]).resolve()
    git_info = resolve_egg_mind_git_ref(egg_mind_dir, ref=ref)
    sha = str(git_info["sha"])
    sz_sha: str | None = None
    try:
        sz_info = resolve_subzero_git_info(_locate_subzero_package_dir(vars_map))
        sz_sha = str(sz_info["sha"]) if sz_info.get("sha") else None
    except Exception:
        sz_sha = None
    tag = egg_mind_image_tag(ref, sha, subzero_sha=sz_sha)

    if not dry_run and (force_rebuild or not docker_image_exists(tag)):
        print(
            f"Building Docker image {tag} from egg-mind ref {ref} ({git_info['short_sha']})...",
            file=sys.stderr,
        )
        build_docker_image(
            image=tag,
            pi_package=pi_package,
            reggiellm_base=reggiellm_base,
            reggiellm_dir=reggiellm_dir,
            use_local_reggiellm=use_local_reggiellm,
            no_cache=force_rebuild,
            dry_run=False,
            root=base,
            egg_mind_ref=ref,
        )
    return tag, git_info


def read_subzero_package_version(pkg_dir: Path) -> str | None:
    """Read `version` from a staged subzero `package.json`, returning None if absent/unreadable."""
    manifest = pkg_dir / "package.json"
    if not manifest.is_file():
        return None
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    ver = doc.get("version")
    return str(ver).strip() if isinstance(ver, str) and ver.strip() else None


def check_subzero_package_freshness(pkg_dir: Path) -> str | None:
    """Return a warning message if `pkg_dir` appears stale compared to its parent subzero checkout."""
    parent_manifest = pkg_dir.parent / "package.json"
    if not parent_manifest.is_file():
        return None
    pkg_ver = read_subzero_package_version(pkg_dir)
    repo_ver = read_subzero_package_version(pkg_dir.parent)
    if pkg_ver and repo_ver and pkg_ver != repo_ver:
        return (
            f"Stale subzero dist-pi-package detected: {pkg_dir} is v{pkg_ver}, "
            f"but parent checkout {pkg_dir.parent} is v{repo_ver}. "
            f"Run `npm --prefix {pkg_dir.parent} run release:pi:build` first."
        )
    pkg_bundle = pkg_dir / "dist" / "pi-extension.js"
    repo_bundle = pkg_dir.parent / "dist" / "pi-extension.js"
    if pkg_bundle.is_file() and repo_bundle.is_file():
        try:
            if repo_bundle.stat().st_mtime > pkg_bundle.stat().st_mtime + 1.0:
                return (
                    f"Stale subzero dist-pi-package detected: {repo_bundle} is newer than {pkg_bundle}. "
                    f"Run `npm --prefix {pkg_dir.parent} run release:pi:build` first."
                )
        except OSError:
            pass
    return None


def _locate_subzero_package_dir(vars_map: dict[str, str]) -> Path:
    ext_path = Path(vars_map["SUBZERO_EXT"]).resolve()
    # ext_path is typically <pkg>/dist/pi-extension.js -> package dir is parent.parent
    if ext_path.parent.name == "dist" and (ext_path.parent.parent / "package.json").is_file():
        return ext_path.parent.parent
    if (ext_path.parent / "package.json").is_file():
        return ext_path.parent
    subzero_dir = Path(vars_map["SUBZERO_DIR"]).resolve()
    for rel in ("dist-pi-package", "spike-with-sigil/dist-pi-package"):
        cand = subzero_dir / rel
        if (cand / "dist" / "pi-extension.js").is_file():
            return cand
    raise FileNotFoundError(
        f"Subzero dist-pi-package not found (checked {ext_path} and {subzero_dir}). "
        "Set SUBZERO_DIR or SUBZERO_EXT."
    )


def stage_docker_build_context(
    staging_dir: Path,
    root: Path | None = None,
    reggiellm_dir: Path | None = None,
    use_local_reggiellm: bool = True,
    egg_mind_ref: str | None = None,
) -> Path:
    """Assemble a clean self-contained Docker build context with zero personal configs or secrets."""
    base = (root or repo_root()).resolve()
    vars_map = default_path_vars(base)

    egg_mind_dir = Path(vars_map["EGG_MIND_DIR"]).resolve()
    staging = Path(staging_dir).resolve()
    staging.mkdir(parents=True, exist_ok=True)

    egg_dst = staging / "egg-mind"
    if egg_mind_ref is not None and egg_mind_ref.strip():
        git_info = resolve_egg_mind_git_ref(egg_mind_dir, ref=egg_mind_ref)
        with tempfile.TemporaryDirectory(prefix="egg-mind-export-") as export_tmp:
            exported = export_egg_mind_ref(egg_mind_dir, str(git_info["sha"]), Path(export_tmp) / "repo")
            if not (exported / "Cargo.toml").is_file():
                raise FileNotFoundError(
                    f"Exported egg-mind ref {egg_mind_ref!r} ({git_info['short_sha']}) missing Cargo.toml"
                )
            if not (exported / "extensions" / "pi" / "index.mjs").is_file():
                raise FileNotFoundError(
                    f"Exported egg-mind ref {egg_mind_ref!r} ({git_info['short_sha']}) missing extensions/pi/index.mjs"
                )
            egg_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("Cargo.toml", "Cargo.lock"):
                src_file = exported / fname
                if src_file.is_file():
                    shutil.copy2(src_file, egg_dst / fname)
            for subdir in ("src", "kernel", "extensions/pi", "skills"):
                src_sub = exported / subdir
                if src_sub.is_dir():
                    shutil.copytree(
                        src_sub,
                        egg_dst / subdir,
                        ignore=shutil.ignore_patterns("node_modules", ".git", "__pycache__", "*.pyc"),
                        dirs_exist_ok=True,
                    )
        print(
            f"Staged egg-mind ref {git_info['ref']} ({git_info['short_sha']}) into Docker build context",
            file=sys.stderr,
        )
    else:
        if not (egg_mind_dir / "Cargo.toml").is_file():
            raise FileNotFoundError(
                f"egg-mind repository not found at {egg_mind_dir} (missing Cargo.toml). Set EGG_MIND_DIR."
            )
        if not (egg_mind_dir / "extensions" / "pi" / "index.mjs").is_file():
            raise FileNotFoundError(
                f"egg-mind Pi extension not found under {egg_mind_dir / 'extensions' / 'pi'}"
            )
        egg_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("Cargo.toml", "Cargo.lock"):
            src_file = egg_mind_dir / fname
            if src_file.is_file():
                shutil.copy2(src_file, egg_dst / fname)
        for subdir in ("src", "kernel", "extensions/pi", "skills"):
            src_sub = egg_mind_dir / subdir
            if src_sub.is_dir():
                shutil.copytree(
                    src_sub,
                    egg_dst / subdir,
                    ignore=shutil.ignore_patterns("node_modules", ".git", "__pycache__", "*.pyc"),
                    dirs_exist_ok=True,
                )

    subzero_pkg_dir = _locate_subzero_package_dir(vars_map)
    stale_warning = check_subzero_package_freshness(subzero_pkg_dir)
    if stale_warning:
        print(f"WARNING: {stale_warning}", file=sys.stderr)

    dockerfile_src = base / "docker" / "Dockerfile"
    entrypoint_src = base / "docker" / "entrypoint.sh"
    if not dockerfile_src.is_file() or not entrypoint_src.is_file():
        raise FileNotFoundError(f"Missing docker/Dockerfile or docker/entrypoint.sh under {base}")

    shutil.copy2(dockerfile_src, staging / "Dockerfile")
    shutil.copy2(entrypoint_src, staging / "entrypoint.sh")

    # Copy subzero dist-pi-package
    sz_dst = staging / "subzero" / "dist-pi-package"
    shutil.copytree(
        subzero_pkg_dir,
        sz_dst,
        ignore=shutil.ignore_patterns(".git", "node_modules"),
        dirs_exist_ok=True,
    )

    # Stage reggiellm-pi (either local copy or empty dir so Dockerfile fetches from http://qdash/release.json)
    reggie_dst = staging / "reggiellm-pi"
    reggie_src: Path | None = None
    if reggiellm_dir is not None:
        reggie_src = Path(reggiellm_dir).expanduser().resolve()
        if not (reggie_src / "package.json").is_file():
            raise FileNotFoundError(f"reggiellm-pi package.json not found at {reggie_src}")
    elif use_local_reggiellm:
        reggie_src = _detect_local_reggiellm_dir()

    if reggie_src is not None:
        shutil.copytree(
            reggie_src,
            reggie_dst,
            ignore=shutil.ignore_patterns(".git", "node_modules", ".reggiellm-pi-state"),
            dirs_exist_ok=True,
        )
    else:
        reggie_dst.mkdir(parents=True, exist_ok=True)
        (reggie_dst / ".keep").write_text("", encoding="utf-8")

    return staging


def build_docker_image(
    image: str | None = DEFAULT_DOCKER_IMAGE,
    pi_package: str = DEFAULT_PI_NPM_PACKAGE,
    reggiellm_base: str = DEFAULT_REGGIELLM_BASE,
    reggiellm_dir: Path | None = None,
    use_local_reggiellm: bool = True,
    no_cache: bool = False,
    dry_run: bool = False,
    root: Path | None = None,
    egg_mind_ref: str | None = None,
) -> list[str]:
    """Stage build context and build the isolated `egg-bench` Docker image."""
    base = (root or repo_root()).resolve()
    resolved_image = image
    if egg_mind_ref is not None and egg_mind_ref.strip():
        if not resolved_image or resolved_image == DEFAULT_DOCKER_IMAGE:
            vars_map = default_path_vars(base)
            git_info = resolve_egg_mind_git_ref(Path(vars_map["EGG_MIND_DIR"]), ref=egg_mind_ref)
            sz_sha: str | None = None
            try:
                sz_info = resolve_subzero_git_info(_locate_subzero_package_dir(vars_map))
                sz_sha = str(sz_info["sha"]) if sz_info.get("sha") else None
            except Exception:
                sz_sha = None
            resolved_image = egg_mind_image_tag(egg_mind_ref, str(git_info["sha"]), subzero_sha=sz_sha)
    if not resolved_image:
        resolved_image = DEFAULT_DOCKER_IMAGE

    with tempfile.TemporaryDirectory(prefix="egg-bench-docker-ctx-") as tmp:
        ctx_dir = stage_docker_build_context(
            staging_dir=Path(tmp),
            root=base,
            reggiellm_dir=reggiellm_dir,
            use_local_reggiellm=use_local_reggiellm,
            egg_mind_ref=egg_mind_ref,
        )
        sz_ver = read_subzero_package_version(ctx_dir / "subzero" / "dist-pi-package")
        if sz_ver:
            print(f"Staged subzero-pi v{sz_ver} into Docker build context", file=sys.stderr)
        cmd: list[str] = [
            "docker",
            "build",
            "-t",
            resolved_image,
            *resolve_docker_extra_hosts(),
            "--build-arg",
            f"PI_NPM_PACKAGE={pi_package}",
            "--build-arg",
            f"REGGIELLM_BASE={reggiellm_base}",
        ]
        if no_cache:
            cmd.append("--no-cache")
        cmd.append(str(ctx_dir))

        if dry_run:
            return cmd

        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"docker build failed with exit code {proc.returncode}")
        return cmd
