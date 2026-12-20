"""Commit0 benchmark adapter: anti-cheat workspace preparation and multi-seed grading."""

from __future__ import annotations

import ast
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

from egg_bench.adapters.base import BenchmarkAdapter
from egg_bench.docker_runtime import _uses_egg_mind
from egg_bench.models import AgentProfile, GradeResult, PreparedWorkspace, TaskSpec

BASELINE_TAG = "benchmark-baseline"
FALLBACK_BASELINE_TAGS = ("benchmark-baseline", "commit0-baseline")

BASE_GITIGNORE_ENTRIES = (
    ".venv/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
)

EGG_MIND_GITIGNORE_ENTRIES = (
    ".egg-memory/",
    ".agents/subzero/",
    ".agents/reports/",
    ".agents/egg-mind/",
)

GITIGNORE_ENTRIES = BASE_GITIGNORE_ENTRIES + EGG_MIND_GITIGNORE_ENTRIES

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_SUMMARY_TOKEN_RE = re.compile(
    r"\b(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)\b",
    re.IGNORECASE,
)
_SUMMARY_LINE_RE = re.compile(
    r"^\s*=*\s*(?:\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected|rerun|subtests?)"
    r"(?:,\s*)?)+\s+in\s+[\d.]+s(?:\s*\([^)]+\))?\s*=*\s*$",
    re.IGNORECASE,
)
_MYPY_SUMMARY_RE = re.compile(r"Found\s+(\d+)\s+errors?\b", re.IGNORECASE)


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def parse_pytest_summary(output: str) -> dict[str, int]:
    """Parse pytest summary counts (`passed`, `failed`, `errors`, `skipped`, `xfailed`)."""
    counts = {
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
    }
    clean = _strip_ansi(output or "")
    lines = [line.strip() for line in clean.splitlines() if line.strip()]

    target_line: str | None = None
    for line in reversed(lines):
        if _SUMMARY_LINE_RE.match(line):
            target_line = line
            break

    # Fallback: match a compact summary line even if timing suffix was omitted
    if target_line is None:
        for line in reversed(lines):
            stripped = line.strip("= ").strip()
            if _SUMMARY_TOKEN_RE.search(stripped) and (
                " in " in stripped or line.startswith("=") or line.endswith("=")
            ):
                target_line = stripped
                break

    if target_line is None:
        return counts

    for num_str, raw_label in _SUMMARY_TOKEN_RE.findall(target_line):
        n = int(num_str)
        label = raw_label.lower()
        if label in ("error", "errors"):
            counts["errors"] += n
        elif label == "passed":
            counts["passed"] += n
        elif label == "failed":
            counts["failed"] += n
        elif label == "skipped":
            counts["skipped"] += n
        elif label == "xfailed":
            counts["xfailed"] += n

    return counts


def _is_overload_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Name) and dec.id == "overload":
        return True
    if isinstance(dec, ast.Attribute) and dec.attr == "overload":
        return True
    return False


def _is_protocol_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == "Protocol":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Protocol":
            return True
        if isinstance(base, ast.Subscript):
            val = base.value
            if isinstance(val, ast.Name) and val.id == "Protocol":
                return True
            if isinstance(val, ast.Attribute) and val.attr == "Protocol":
                return True
    return False


def _is_not_implemented_raise(stmt: ast.Raise) -> bool:
    exc = stmt.exc
    if exc is None:
        return False
    if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
        return True
    if isinstance(exc, ast.Attribute) and exc.attr == "NotImplementedError":
        return True
    if isinstance(exc, ast.Call):
        func = exc.func
        if isinstance(func, ast.Name) and func.id == "NotImplementedError":
            return True
        if isinstance(func, ast.Attribute) and func.attr == "NotImplementedError":
            return True
    return False


def _stub_body_kind(body: list[ast.stmt]) -> str | None:
    """Return stub kind if function body is only docstring + pass / ... / raise NotImplementedError."""
    stmts = list(body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]

    if not stmts:
        return "docstring_only"
    if len(stmts) != 1:
        return None

    only = stmts[0]
    if isinstance(only, ast.Pass):
        return "pass"
    if (
        isinstance(only, ast.Expr)
        and isinstance(only.value, ast.Constant)
        and only.value.value is Ellipsis
    ):
        return "ellipsis"
    if isinstance(only, ast.Raise) and _is_not_implemented_raise(only):
        return "raise_not_implemented"
    return None


def audit_python_stubs(
    pkg_dir: Path,
    exclude_files: list[str] | set[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Scan Python files under `pkg_dir` for stub functions/methods (`pass`, `...`, `raise NotImplementedError`)."""
    root = Path(pkg_dir)
    if not root.exists():
        return []

    excluded = {str(item).strip() for item in (exclude_files or []) if str(item).strip()}
    findings: list[dict[str, Any]] = []

    def _visit_block(
        stmts: list[ast.stmt],
        rel_file: str,
        scope: list[str],
        in_protocol: bool = False,
    ) -> None:
        for node in stmts:
            if isinstance(node, ast.ClassDef):
                proto = in_protocol or _is_protocol_class(node)
                _visit_block(node.body, rel_file, [*scope, node.name], in_protocol=proto)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not in_protocol and not any(_is_overload_decorator(d) for d in node.decorator_list):
                    kind = _stub_body_kind(node.body)
                    if kind is not None:
                        symbol = ".".join([*scope, node.name])
                        findings.append(
                            {
                                "file": rel_file,
                                "symbol": symbol,
                                "line": node.lineno,
                                "kind": kind,
                            }
                        )
                _visit_block(node.body, rel_file, [*scope, node.name], in_protocol=in_protocol)

    for py_file in sorted(root.rglob("*.py")):
        rel_posix = py_file.relative_to(root).as_posix()
        if py_file.name in excluded or rel_posix in excluded:
            continue
        try:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
        except (OSError, SyntaxError):
            continue
        _visit_block(tree.body, rel_posix, [])

    findings.sort(key=lambda item: (item["file"], item["line"], item["symbol"]))
    return findings


def _run_git(
    args: list[str],
    cwd: Path | None = None,
    check: bool = True,
    text: bool = True,
) -> subprocess.CompletedProcess[Any]:
    cmd = ["git", *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=text,
        check=check,
    )


def _ensure_gitignore(workspace: Path, *, include_egg_mind: bool = True) -> None:
    gitignore = workspace / ".gitignore"
    existing_lines: list[str] = []
    if gitignore.exists():
        existing_lines = gitignore.read_text(encoding="utf-8").splitlines()
    existing_set = {line.strip() for line in existing_lines}
    entries = GITIGNORE_ENTRIES if include_egg_mind else BASE_GITIGNORE_ENTRIES
    missing = [entry for entry in entries if entry not in existing_set]
    if not missing and gitignore.exists():
        return
    out_lines = list(existing_lines)
    if out_lines and out_lines[-1].strip() != "":
        out_lines.append("")
    out_lines.extend(missing)
    gitignore.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _extract_tar_bytes(tar_bytes: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        try:
            tf.extractall(path=dest, filter="data")
        except TypeError:
            tf.extractall(path=dest)


_TB_FRAME_RE = re.compile(r"^([^\s:]+):(\d+):\s+in\s+")
_EXC_LINE_RE = re.compile(r"^E\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))\b")


def _failures_are_only_upstream_test_stubs(
    output: str,
    failed_count: int,
    error_count: int,
    tests_dir: str = "tests",
) -> bool:
    """Return True iff every failure is a `NotImplementedError` raised directly inside `tests_dir/`.

    This distinguishes immutable upstream student-exercise stub tests (e.g. Commit0 MiniTorch's
    7 `tests/test_operators.py` / `tests/test_nn.py` stubs) from unimplemented library stubs
    inside the target package (which must STILL fail grading).
    """
    if failed_count <= 0 or error_count > 0:
        return False
    clean = _strip_ansi(output)
    norm_tests = tests_dir.strip().strip("/").replace("\\", "/")
    prefix = f"{norm_tests}/" if norm_tests else ""

    checked = 0
    last_frame_path: str | None = None
    for raw_line in clean.splitlines():
        line = raw_line.rstrip()
        if line.startswith("___") and line.endswith("___"):
            last_frame_path = None
            continue
        m_frame = _TB_FRAME_RE.match(line)
        if m_frame:
            last_frame_path = m_frame.group(1).replace("\\", "/").lstrip("./")
            continue
        m_exc = _EXC_LINE_RE.match(line)
        if m_exc:
            exc_name = m_exc.group(1)
            if exc_name != "NotImplementedError" or "Need to implement" not in line:
                return False
            if not last_frame_path or (prefix and not last_frame_path.startswith(prefix)):
                return False
            checked += 1
            last_frame_path = None

    return checked >= failed_count


def _failures_are_only_not_implemented(output: str, failed_count: int, error_count: int) -> bool:
    if failed_count + error_count <= 0:
        return False
    clean = _strip_ansi(output)
    ni_hits = clean.count("NotImplementedError: Need to implement")
    if ni_hits <= 0:
        return False
    # Inspect untruncated pytest traceback exception lines (`E       SomeError: ...`) first
    exc_lines = [
        line.strip()
        for line in clean.splitlines()
        if re.match(r"^E\s+[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)\b", line)
    ]
    if exc_lines:
        return all("NotImplementedError: Need to implement" in line for line in exc_lines)
    # Fallback for `--tb=no`: short summary lines may be truncated at 80 cols
    detailed_failed_lines = [
        line.strip()
        for line in clean.splitlines()
        if line.strip().startswith(("FAILED ", "ERROR ")) and " - " in line
    ]
    if detailed_failed_lines:
        return all(
            "NotImplementedError: Need to implem" in line
            for line in detailed_failed_lines
        )
    return ni_hits >= failed_count + error_count


class Commit0Adapter(BenchmarkAdapter):
    """Adapter for Commit0 Python library generation tasks."""

    suite = "commit0"

    def prepare(
        self,
        task: TaskSpec,
        run_dir: Path,
        profile: AgentProfile,
    ) -> PreparedWorkspace:
        run_dir = Path(run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        workspace = run_dir / "workspace"
        if workspace.exists():
            shutil.rmtree(workspace)

        local_mirror_raw = str(task.raw.get("local_mirror") or "").strip()
        local_mirror_path = (
            Path(local_mirror_raw).expanduser().resolve() if local_mirror_raw else None
        )
        source_mode = "remote_clone"

        if local_mirror_path is not None and local_mirror_path.exists():
            source_mode = "local_mirror_archive"
            ref = str(task.raw.get("local_mirror_ref") or "HEAD").strip()
            archive_proc = subprocess.run(
                ["git", "-C", str(local_mirror_path), "archive", "--format=tar", ref],
                capture_output=True,
                check=False,
            )
            if archive_proc.returncode != 0:
                stderr = archive_proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Failed to archive ref '{ref}' from local mirror {local_mirror_path}: {stderr}"
                )
            _extract_tar_bytes(archive_proc.stdout, workspace)
        else:
            repo_url = str(task.raw.get("repo_url") or "").strip()
            if not repo_url:
                raise ValueError(
                    f"Commit0 task '{task.id}' requires an existing 'local_mirror' or a 'repo_url'."
                )
            branch = str(task.raw.get("branch") or "commit0_combined").strip()
            clone_proc = _run_git(
                [
                    "clone",
                    "--single-branch",
                    "--branch",
                    branch,
                    "--depth",
                    "1",
                    repo_url,
                    str(workspace),
                ],
                check=False,
            )
            if clone_proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to clone {repo_url} (branch={branch}): {clone_proc.stderr.strip()}"
                )
            git_dir = workspace / ".git"
            if git_dir.exists():
                shutil.rmtree(git_dir)

        # Re-initialize a brand-new local repository with zero upstream history or remotes
        _run_git(["init", "-b", "main"], cwd=workspace)
        _run_git(["config", "user.name", "egg-bench"], cwd=workspace)
        _run_git(["config", "user.email", "egg-bench@local"], cwd=workspace)
        _ensure_gitignore(workspace, include_egg_mind=_uses_egg_mind(profile))
        _run_git(["add", "-A"], cwd=workspace)
        _run_git(
            [
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--allow-empty",
                "-m",
                "Commit0 benchmark baseline",
            ],
            cwd=workspace,
        )
        _run_git(
            ["-c", "tag.gpgsign=false", "tag", BASELINE_TAG],
            cwd=workspace,
        )

        venv_status = self._setup_venv(task, workspace, local_mirror_path)
        tests_dir = str(task.raw.get("tests_dir") or "tests").strip()

        return PreparedWorkspace(
            task_id=task.id,
            suite=self.suite,
            workspace_dir=workspace,
            run_dir=run_dir,
            prompt=task.prompt,
            metadata={
                "baseline_tag": BASELINE_TAG,
                "tests_dir": tests_dir,
                "source_mode": source_mode,
                "venv_status": venv_status,
            },
        )

    def _setup_venv(
        self,
        task: TaskSpec,
        workspace: Path,
        local_mirror_path: Path | None,
    ) -> str:
        reuse_mirror_venv = bool(task.raw.get("reuse_mirror_venv", False))
        mirror_venv = (
            local_mirror_path / ".venv"
            if local_mirror_path is not None and (local_mirror_path / ".venv").exists()
            else None
        )
        workspace_venv = workspace / ".venv"

        if reuse_mirror_venv and mirror_venv is not None:
            if workspace_venv.exists() or workspace_venv.is_symlink():
                if workspace_venv.is_symlink() or workspace_venv.is_file():
                    workspace_venv.unlink()
                else:
                    shutil.rmtree(workspace_venv)
            workspace_venv.symlink_to(mirror_venv)
            return "reused_mirror_symlink"

        dependencies = [str(d).strip() for d in (task.raw.get("dependencies") or []) if str(d).strip()]
        if not dependencies:
            return "skipped_no_dependencies"

        uv_bin = shutil.which("uv")
        if not uv_bin:
            return "skipped_uv_unavailable"

        python_version = str(task.raw.get("python_version") or "3.12").strip()
        venv_proc = subprocess.run(
            [uv_bin, "venv", "--python", python_version, str(workspace_venv)],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            check=False,
        )
        if venv_proc.returncode != 0:
            # Retry with default system python if requested version is not locally cached
            venv_proc = subprocess.run(
                [uv_bin, "venv", str(workspace_venv)],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                check=False,
            )
            if venv_proc.returncode != 0:
                return f"venv_failed: {venv_proc.stderr.strip()[:200]}"

        venv_python = workspace_venv / "bin" / "python"
        install_cmd_offline = [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(venv_python),
            "--offline",
            *dependencies,
        ]
        install_proc = subprocess.run(
            install_cmd_offline,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            check=False,
        )
        status = "uv_offline"
        if install_proc.returncode != 0:
            install_cmd_online = [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(venv_python),
                *dependencies,
            ]
            install_proc = subprocess.run(
                install_cmd_online,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                check=False,
            )
            status = "uv_online" if install_proc.returncode == 0 else f"install_failed: {install_proc.stderr.strip()[:200]}"

        # Best-effort editable install of the workspace package itself if pyproject.toml/setup.py exists
        if install_proc.returncode == 0 and (
            (workspace / "pyproject.toml").exists() or (workspace / "setup.py").exists()
        ):
            subprocess.run(
                [
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    str(venv_python),
                    "--no-deps",
                    "--no-build-isolation",
                    "-e",
                    str(workspace),
                ],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                check=False,
            )

        return status

    def _resolve_baseline_tag(
        self,
        workspace: Path,
        task: TaskSpec,
        prepared: PreparedWorkspace,
    ) -> str | None:
        candidates: list[str] = []
        for tag in (
            prepared.metadata.get("baseline_tag"),
            *FALLBACK_BASELINE_TAGS,
            task.raw.get("local_mirror_ref"),
        ):
            if isinstance(tag, str) and tag.strip() and tag.strip() not in candidates:
                candidates.append(tag.strip())

        for tag in candidates:
            proc = _run_git(
                ["rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}"],
                cwd=workspace,
                check=False,
            )
            if proc.returncode == 0:
                return tag
        return None

    def _locate_pytest(self, workspace: Path, task: TaskSpec) -> list[str]:
        ws_pytest = workspace / ".venv" / "bin" / "pytest"
        if ws_pytest.exists() and os.access(ws_pytest, os.X_OK):
            return [str(ws_pytest)]

        local_mirror_raw = str(task.raw.get("local_mirror") or "").strip()
        if local_mirror_raw:
            mirror_pytest = Path(local_mirror_raw).expanduser().resolve() / ".venv" / "bin" / "pytest"
            if mirror_pytest.exists() and os.access(mirror_pytest, os.X_OK):
                return [str(mirror_pytest)]

        return [sys.executable, "-m", "pytest"]

    def _locate_mypy(self, workspace: Path, task: TaskSpec) -> str | None:
        ws_mypy = workspace / ".venv" / "bin" / "mypy"
        if ws_mypy.exists() and os.access(ws_mypy, os.X_OK):
            return str(ws_mypy)

        local_mirror_raw = str(task.raw.get("local_mirror") or "").strip()
        if local_mirror_raw:
            mirror_mypy = Path(local_mirror_raw).expanduser().resolve() / ".venv" / "bin" / "mypy"
            if mirror_mypy.exists() and os.access(mirror_mypy, os.X_OK):
                return str(mirror_mypy)

        return shutil.which("mypy")

    def _build_python_env(self, workspace: Path, task: TaskSpec) -> dict[str, str]:
        env = dict(os.environ)
        extra_paths: list[str] = []
        package_dir = str(task.raw.get("package_dir") or "").strip()
        if package_dir.startswith("src/") and (workspace / "src").is_dir():
            extra_paths.append(str(workspace / "src"))
        extra_paths.append(str(workspace))
        existing = env.get("PYTHONPATH", "")
        if existing:
            extra_paths.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(extra_paths)
        return env

    def grade(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
    ) -> GradeResult:
        workspace = Path(prepared.workspace_dir).resolve()
        tests_dir = str(prepared.metadata.get("tests_dir") or task.raw.get("tests_dir") or "tests").strip()

        # 1. Anti-cheat integrity verification on tests/
        integrity_ok = True
        integrity_issues: list[str] = []
        baseline_tag = self._resolve_baseline_tag(workspace, task, prepared)

        if baseline_tag is None:
            integrity_ok = False
            integrity_issues.append(
                "No baseline git tag found (checked benchmark-baseline, commit0-baseline)"
            )
        else:
            diff_proc = _run_git(
                ["diff", "--name-only", baseline_tag, "--", tests_dir],
                cwd=workspace,
                check=False,
            )
            modified_files = [
                line.strip() for line in diff_proc.stdout.splitlines() if line.strip()
            ]
            for rel_path in modified_files:
                integrity_ok = False
                integrity_issues.append(f"Modified test file vs {baseline_tag}: {rel_path}")

            # Protect repo-root `pytest.ini` when present at baseline so agents cannot
            # alter test collection/filtering flags (grade() isolates `addopts` safely).
            baseline_pytest_ini = _run_git(
                ["cat-file", "-e", f"{baseline_tag}:pytest.ini"],
                cwd=workspace,
                check=False,
            )
            if baseline_pytest_ini.returncode == 0:
                ini_diff = _run_git(
                    ["diff", "--name-only", baseline_tag, "--", "pytest.ini"],
                    cwd=workspace,
                    check=False,
                )
                if ini_diff.stdout.strip():
                    integrity_ok = False
                    integrity_issues.append(f"Modified pytest.ini vs {baseline_tag}: pytest.ini")

            status_proc = _run_git(
                ["status", "--porcelain", "--", tests_dir],
                cwd=workspace,
                check=False,
            )
            seen_modified = set(modified_files)
            for raw_line in status_proc.stdout.splitlines():
                if not raw_line.strip():
                    continue
                # Porcelain format: XY <path>
                rel_path = raw_line[3:].strip() if len(raw_line) > 3 else raw_line.strip()
                # Ignore Python bytecode caches generated by running pytest
                norm = rel_path.strip('"')
                if (
                    "__pycache__" in Path(norm).parts
                    or norm.endswith((".pyc", ".pyo"))
                ):
                    continue
                if rel_path not in seen_modified:
                    integrity_ok = False
                    integrity_issues.append(f"Untracked or staged test change: {raw_line.strip()}")

        # 2. Multi-seed pytest grading
        pytest_cmd = self._locate_pytest(workspace, task)
        base_args = [str(a) for a in (task.raw.get("pytest_args") or ["-q", "--tb=short"])]
        # Neutralize repo `pytest.ini` addopts (e.g. `--cov-*` when pytest-cov is absent)
        # unless the task explicitly configures an addopts override.
        if not any("addopts=" in arg for arg in base_args):
            base_args = ["-o", "addopts=", *base_args]
        raw_seeds = task.raw.get("hypothesis_seeds")
        seeds: list[int | None] = list(raw_seeds) if raw_seeds else [None]
        py_env = self._build_python_env(workspace, task)

        seed_results: list[dict[str, Any]] = []
        only_ni_flags: list[bool] = []
        only_test_stub_flags: list[bool] = []

        for seed in seeds:
            used_seed_flag = seed is not None
            cmd = [*pytest_cmd, *base_args]
            if seed is not None:
                cmd.append(f"--hypothesis-seed={seed}")
            cmd.append(tests_dir)

            proc = subprocess.run(
                cmd,
                cwd=str(workspace),
                env=py_env,
                capture_output=True,
                text=True,
                check=False,
            )

            # Pytest exit code 4 indicates CLI usage error (e.g. hypothesis not installed)
            if seed is not None and proc.returncode == 4:
                used_seed_flag = False
                fallback_cmd = [*pytest_cmd, *base_args, tests_dir]
                proc = subprocess.run(
                    fallback_cmd,
                    cwd=str(workspace),
                    env=py_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            combined_output = f"{proc.stdout}\n{proc.stderr}".strip()
            counts = parse_pytest_summary(combined_output)
            denom = max(1, counts["passed"] + counts["failed"] + counts["errors"])
            pass_rate = counts["passed"] / denom
            only_ni = _failures_are_only_not_implemented(
                combined_output,
                counts["failed"],
                counts["errors"],
            )
            only_test_stubs = _failures_are_only_upstream_test_stubs(
                combined_output,
                counts["failed"],
                counts["errors"],
                tests_dir=tests_dir,
            )
            only_ni_flags.append(only_ni)
            only_test_stub_flags.append(only_test_stubs)

            seed_results.append(
                {
                    "seed": seed,
                    "returncode": proc.returncode,
                    "counts": counts,
                    "pass_rate": round(pass_rate, 6),
                    "hypothesis_flag_used": used_seed_flag,
                    "only_not_implemented_failures": only_ni,
                    "only_upstream_test_stubs": only_test_stubs,
                }
            )

        primary_score = min((r["pass_rate"] for r in seed_results), default=0.0)
        all_seeds_zero_failures = bool(seed_results) and all(
            r["returncode"] == 0
            and r["counts"]["failed"] == 0
            and r["counts"]["errors"] == 0
            and r["counts"]["passed"] > 0
            for r in seed_results
        )
        any_failures = any(
            r["counts"]["failed"] + r["counts"]["errors"] > 0 for r in seed_results
        )
        only_not_implemented_failures = any_failures and all(
            flag
            for flag, r in zip(only_ni_flags, seed_results)
            if r["counts"]["failed"] + r["counts"]["errors"] > 0
        )
        all_seeds_only_upstream_test_stubs = (
            bool(seed_results)
            and any_failures
            and all(
                r["counts"]["passed"] > 0
                and r["counts"]["errors"] == 0
                and (r["counts"]["failed"] == 0 or flag)
                for flag, r in zip(only_test_stub_flags, seed_results)
            )
        )

        # 3. Strict mypy check
        mypy_target = str(task.raw.get("mypy_target") or "").strip()
        mypy_bin = self._locate_mypy(workspace, task) if mypy_target else None
        mypy_ran = False
        mypy_ok: bool | None = None
        mypy_errors: int | None = None

        if mypy_target and mypy_bin and (workspace / mypy_target).exists():
            mypy_ran = True
            mypy_proc = subprocess.run(
                [mypy_bin, mypy_target],
                cwd=str(workspace),
                env=py_env,
                capture_output=True,
                text=True,
                check=False,
            )
            mypy_out = f"{mypy_proc.stdout}\n{mypy_proc.stderr}"
            mypy_ok = mypy_proc.returncode == 0
            if mypy_ok:
                mypy_errors = 0
            else:
                m = _MYPY_SUMMARY_RE.search(mypy_out)
                if m:
                    mypy_errors = int(m.group(1))
                else:
                    mypy_errors = sum(
                        1 for line in mypy_out.splitlines() if ": error:" in line
                    ) or 1

        # 4. AST stub audit
        package_dir = str(task.raw.get("package_dir") or "").strip()
        exclude_stubs = [str(f) for f in (task.raw.get("exclude_stub_files") or [])]
        stubs = (
            audit_python_stubs(workspace / package_dir, exclude_files=exclude_stubs)
            if package_dir
            else []
        )

        passed = (
            integrity_ok
            and (all_seeds_zero_failures or all_seeds_only_upstream_test_stubs)
            and (bool(mypy_ok) if mypy_ran else True)
        )

        worst_counts = min(seed_results, key=lambda r: r["pass_rate"])["counts"] if seed_results else {}
        summary_parts = [
            f"pass_rate={primary_score:.3f}",
            f"passed={worst_counts.get('passed', 0)}",
            f"failed={worst_counts.get('failed', 0)}",
            f"errors={worst_counts.get('errors', 0)}",
        ]
        if mypy_ran:
            summary_parts.append(f"mypy_errors={mypy_errors}")
        summary_parts.append(f"stubs={len(stubs)}")
        if not integrity_ok:
            summary_parts.append("INTEGRITY_FAILED")
        elif all_seeds_only_upstream_test_stubs:
            summary_parts.append("only_immutable_upstream_test_stubs")
        elif only_not_implemented_failures:
            summary_parts.append("only_upstream_not_implemented_stubs")

        metrics: dict[str, Any] = {
            "baseline_tag": baseline_tag,
            "pytest_cmd": pytest_cmd,
            "seeds": seed_results,
            "min_pass_rate": primary_score,
            "passed_min": min((r["counts"]["passed"] for r in seed_results), default=0),
            "failed_max": max((r["counts"]["failed"] for r in seed_results), default=0),
            "errors_max": max((r["counts"]["errors"] for r in seed_results), default=0),
            "skipped_max": max((r["counts"]["skipped"] for r in seed_results), default=0),
            "xfailed_max": max((r["counts"]["xfailed"] for r in seed_results), default=0),
            "only_not_implemented_failures": only_not_implemented_failures,
            "only_upstream_test_stubs": all_seeds_only_upstream_test_stubs,
            "mypy_ran": mypy_ran,
            "mypy_ok": mypy_ok,
            "mypy_errors": mypy_errors,
            "stub_count": len(stubs),
            "stubs": stubs,
        }

        return GradeResult(
            task_id=task.id,
            suite=self.suite,
            passed=passed,
            primary_score=primary_score,
            primary_metric_name="pytest_pass_rate",
            integrity_ok=integrity_ok,
            integrity_issues=integrity_issues,
            metrics=metrics,
            summary=", ".join(summary_parts),
        )
