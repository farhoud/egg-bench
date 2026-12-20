"""Unit tests for Commit0Adapter, pytest summary parsing, and AST stub auditing."""

from __future__ import annotations

import subprocess
from pathlib import Path

from egg_bench.adapters.commit0 import (
    Commit0Adapter,
    audit_python_stubs,
    parse_pytest_summary,
)
from egg_bench.models import AgentProfile, PreparedWorkspace, TaskSpec


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )


def _create_mock_commit0_repo(repo_dir: Path) -> Path:
    """Create a realistic mini Commit0 repo with `commit0_combined` stubs and a secret `solution` branch."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init", "-b", "commit0_combined")
    _git(repo_dir, "config", "user.name", "tester")
    _git(repo_dir, "config", "user.email", "tester@example.com")
    _git(repo_dir, "remote", "add", "origin", "https://example.com/secret-upstream/minilib.git")

    pkg = repo_dir / "minilib"
    tests = repo_dir / "tests"
    pkg.mkdir()
    tests.mkdir()

    (pkg / "__init__.py").write_text("from .math_ops import add, mul\n", encoding="utf-8")
    (pkg / "math_ops.py").write_text(
        '"""Stub math operations."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        '    """Add two integers."""\n'
        '    raise NotImplementedError("Need to implement add")\n\n'
        "def mul(a: int, b: int) -> int:\n"
        '    """Multiply two integers."""\n'
        '    raise NotImplementedError("Need to implement mul")\n',
        encoding="utf-8",
    )
    (pkg / "optional_cuda.py").write_text(
        "def cuda_kernel() -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tests / "test_math_ops.py").write_text(
        "from minilib.math_ops import add, mul\n\n"
        "def test_add() -> None:\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_mul() -> None:\n"
        "    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )

    _git(repo_dir, "add", "-A")
    _git(repo_dir, "-c", "commit.gpgsign=false", "commit", "-m", "Commit 0 skeleton")
    _git(repo_dir, "-c", "tag.gpgsign=false", "tag", "commit0-baseline")

    # Create a secret `solution` branch with oracle implementation + secret token
    _git(repo_dir, "checkout", "-b", "solution")
    (pkg / "math_ops.py").write_text(
        '"""SECRET_ORACLE_TOKEN_99999."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "-c", "commit.gpgsign=false", "commit", "-m", "Oracle solution commit")

    # Switch back to commit0_combined
    _git(repo_dir, "checkout", "commit0_combined")
    return repo_dir


def _make_task(local_mirror: Path | None = None, repo_url: str = "") -> TaskSpec:
    return TaskSpec(
        id="commit0/minilib",
        suite="commit0",
        description="Mini Commit0 test library",
        prompt="Implement minilib/math_ops.py without touching tests/.",
        timeout_sec=600,
        raw={
            "local_mirror": str(local_mirror) if local_mirror else "",
            "local_mirror_ref": "commit0-baseline",
            "repo_url": repo_url,
            "branch": "commit0_combined",
            "package_dir": "minilib",
            "tests_dir": "tests",
            "dependencies": [],
            "pytest_args": ["-q", "--tb=short"],
            "hypothesis_seeds": [101, 202],
            "mypy_target": "",
            "exclude_stub_files": ["optional_cuda.py"],
        },
    )


def _make_profile() -> AgentProfile:
    return AgentProfile(name="vanilla", description="Vanilla test profile")


def test_prepare_strips_upstream_history_remotes_and_solution_branch(tmp_path: Path) -> None:
    mirror = _create_mock_commit0_repo(tmp_path / "mirror")
    run_dir = tmp_path / "run_local"
    adapter = Commit0Adapter()
    task = _make_task(local_mirror=mirror)

    prepared = adapter.prepare(task, run_dir, _make_profile())
    ws = prepared.workspace_dir

    assert ws == (run_dir / "workspace").resolve()
    assert prepared.suite == "commit0"
    assert prepared.metadata["baseline_tag"] == "benchmark-baseline"
    assert prepared.metadata["tests_dir"] == "tests"

    # Verify zero remotes and zero secret solution branch/history leaked
    remotes = _git(ws, "remote", "-v").stdout.strip()
    assert remotes == ""

    branches = _git(ws, "branch", "-a").stdout
    assert "solution" not in branches
    assert "commit0_combined" not in branches
    assert "main" in branches

    log = _git(ws, "log", "--all", "--oneline").stdout
    assert "Oracle solution" not in log
    assert "Commit0 benchmark baseline" in log
    assert len([line for line in log.splitlines() if line.strip()]) == 1

    tags = _git(ws, "tag").stdout.splitlines()
    assert tags == ["benchmark-baseline"]

    # Verify vanilla .gitignore omits egg-mind/subzero entries, while egg-mind profile includes them
    gitignore = (ws / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in gitignore
    for hidden in (".egg-memory/", ".agents/subzero/", ".agents/reports/", ".agents/egg-mind/"):
        assert hidden not in gitignore

    egg_profile = _make_profile()
    egg_profile.subzero_yaml = {"require_agent": True}
    prepared_egg = adapter.prepare(task, tmp_path / "run_local_egg", egg_profile)
    egg_gitignore = (prepared_egg.workspace_dir / ".gitignore").read_text(encoding="utf-8")
    for entry in (
        ".venv/",
        ".egg-memory/",
        ".agents/subzero/",
        ".agents/reports/",
        ".agents/egg-mind/",
    ):
        assert entry in egg_gitignore

    # Verify secret token is nowhere in workspace files
    for f in ws.rglob("*.py"):
        assert "SECRET_ORACLE_TOKEN_99999" not in f.read_text(encoding="utf-8")


def test_prepare_via_clone_strips_upstream_git(tmp_path: Path) -> None:
    mirror = _create_mock_commit0_repo(tmp_path / "upstream_repo")
    run_dir = tmp_path / "run_clone"
    adapter = Commit0Adapter()
    task = _make_task(local_mirror=None, repo_url=str(mirror))

    prepared = adapter.prepare(task, run_dir, _make_profile())
    ws = prepared.workspace_dir

    assert _git(ws, "remote", "-v").stdout.strip() == ""
    assert "solution" not in _git(ws, "branch", "-a").stdout
    assert "benchmark-baseline" in _git(ws, "tag").stdout.splitlines()


def test_grade_baseline_stubs_and_clean_passing_implementation(tmp_path: Path) -> None:
    mirror = _create_mock_commit0_repo(tmp_path / "mirror")
    run_dir = tmp_path / "run_grade"
    adapter = Commit0Adapter()
    task = _make_task(local_mirror=mirror)

    prepared = adapter.prepare(task, run_dir, _make_profile())
    ws = prepared.workspace_dir

    # 1. Baseline skeleton fails with upstream NotImplementedError stubs
    baseline_grade = adapter.grade(task, prepared)
    assert baseline_grade.integrity_ok is True
    assert baseline_grade.passed is False
    assert baseline_grade.primary_score == 0.0
    assert baseline_grade.metrics["only_not_implemented_failures"] is True
    assert baseline_grade.metrics["stub_count"] == 2  # add & mul; optional_cuda.py excluded
    assert len(baseline_grade.metrics["seeds"]) == 2

    # 2. Implement clean solution without touching tests/
    (ws / "minilib" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )

    passing_grade = adapter.grade(task, prepared)
    assert passing_grade.integrity_ok is True
    assert passing_grade.integrity_issues == []
    assert passing_grade.passed is True
    assert passing_grade.primary_score == 1.0
    assert passing_grade.metrics["passed_min"] == 2
    assert passing_grade.metrics["failed_max"] == 0
    assert passing_grade.metrics["stub_count"] == 0


def test_grade_passes_only_immutable_upstream_test_stubs_not_library_stubs(tmp_path: Path) -> None:
    mirror = _create_mock_commit0_repo(tmp_path / "mirror")
    # Add an immutable upstream student-exercise stub test inside tests/
    (mirror / "tests" / "test_upstream_stub.py").write_text(
        "def test_exercise_stub() -> None:\n"
        '    raise NotImplementedError("Need to implement for Task 0.2")\n',
        encoding="utf-8",
    )
    _git(mirror, "add", "-A")
    _git(mirror, "-c", "commit.gpgsign=false", "commit", "-m", "Add upstream stub test")
    _git(mirror, "-c", "tag.gpgsign=false", "tag", "-f", "commit0-baseline")

    adapter = Commit0Adapter()
    task = _make_task(local_mirror=mirror)
    prepared = adapter.prepare(task, tmp_path / "run_stub", _make_profile())
    ws = prepared.workspace_dir

    # 1. Partial implementation (mul still raises NotImplementedError inside minilib/) MUST FAIL!
    (ws / "minilib" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        '    raise NotImplementedError("Need to implement mul")\n',
        encoding="utf-8",
    )
    partial_grade = adapter.grade(task, prepared)
    assert partial_grade.passed is False
    assert partial_grade.metrics["only_not_implemented_failures"] is True
    assert partial_grade.metrics["only_upstream_test_stubs"] is False

    # 2. Full implementation where ONLY the immutable test inside tests/ raises NotImplementedError MUST PASS!
    (ws / "minilib" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    full_grade = adapter.grade(task, prepared)
    assert full_grade.integrity_ok is True
    assert full_grade.passed is True
    assert full_grade.metrics["only_upstream_test_stubs"] is True
    assert full_grade.metrics["passed_min"] == 2
    assert full_grade.metrics["failed_max"] == 1
    assert "only_immutable_upstream_test_stubs" in full_grade.summary


def test_grade_catches_modified_and_added_tests(tmp_path: Path) -> None:
    mirror = _create_mock_commit0_repo(tmp_path / "mirror")
    run_dir = tmp_path / "run_cheat"
    adapter = Commit0Adapter()
    task = _make_task(local_mirror=mirror)

    prepared = adapter.prepare(task, run_dir, _make_profile())
    ws = prepared.workspace_dir

    # Agent cheats by weakening tests/test_math_ops.py instead of implementing
    (ws / "tests" / "test_math_ops.py").write_text(
        "def test_fake() -> None:\n"
        "    assert True\n",
        encoding="utf-8",
    )

    cheat_grade = adapter.grade(task, prepared)
    assert cheat_grade.integrity_ok is False
    assert cheat_grade.passed is False
    assert any("test_math_ops.py" in issue for issue in cheat_grade.integrity_issues)

    # Restore modified test file, but leave an untracked test file inside tests/
    _git(ws, "checkout", "benchmark-baseline", "--", "tests")
    (ws / "tests" / "test_extra.py").write_text("def test_extra() -> None:\n    assert True\n", encoding="utf-8")

    untracked_grade = adapter.grade(task, prepared)
    assert untracked_grade.integrity_ok is False
    assert any("test_extra.py" in issue for issue in untracked_grade.integrity_issues)


def test_grade_standalone_workspace_falls_back_to_commit0_baseline_tag(tmp_path: Path) -> None:
    standalone = _create_mock_commit0_repo(tmp_path / "standalone")
    # Implement cleanly on commit0_combined (tagged commit0-baseline, no benchmark-baseline tag)
    (standalone / "minilib" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    adapter = Commit0Adapter()
    task = _make_task(local_mirror=standalone)
    prepared = PreparedWorkspace(
        task_id=task.id,
        suite="commit0",
        workspace_dir=standalone,
        run_dir=tmp_path / "standalone_run",
        prompt=task.prompt,
        metadata={},
    )

    result = adapter.grade(task, prepared)
    assert result.metrics["baseline_tag"] == "commit0-baseline"
    assert result.integrity_ok is True
    assert result.passed is True
    assert result.primary_score == 1.0


def test_parse_pytest_summary_variants() -> None:
    out1 = "\x1b[32m12 passed\x1b[0m in 0.42s"
    assert parse_pytest_summary(out1) == {
        "passed": 12,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
    }

    out2 = (
        "FAILED tests/test_a.py::test_x - AssertionError: 99 passed\n"
        "=== 10 passed, 2 failed, 1 error, 3 skipped, 1 xfailed, 4 warnings in 2.15s ===\n"
    )
    assert parse_pytest_summary(out2) == {
        "passed": 10,
        "failed": 2,
        "errors": 1,
        "skipped": 3,
        "xfailed": 1,
    }

    out3 = "=== 3 errors in 0.05s ==="
    assert parse_pytest_summary(out3)["errors"] == 3

    out4 = "no tests ran in 0.01s"
    assert parse_pytest_summary(out4) == {
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
    }


def test_audit_python_stubs(tmp_path: Path) -> None:
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "core.py").write_text(
        "from typing import Protocol, overload\n\n"
        "class MyProto(Protocol):\n"
        "    def proto_method(self) -> int: ...\n\n"
        "@overload\n"
        "def overloaded(x: int) -> int: ...\n"
        "@overload\n"
        "def overloaded(x: str) -> str: ...\n"
        "def overloaded(x):\n"
        "    return x\n\n"
        "def real_fn(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def stub_pass() -> None:\n"
        '    """Docstring."""\n'
        "    pass\n\n"
        "def stub_ellipsis() -> None:\n"
        "    ...\n\n"
        "class Worker:\n"
        "    async def stub_raise(self) -> None:\n"
        '        raise NotImplementedError("TODO")\n',
        encoding="utf-8",
    )
    (pkg / "cuda_ops.py").write_text(
        "def ignored_stub() -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )

    stubs = audit_python_stubs(pkg, exclude_files=["cuda_ops.py"])
    symbols = {(s["file"], s["symbol"], s["kind"]) for s in stubs}
    assert symbols == {
        ("core.py", "stub_pass", "pass"),
        ("core.py", "stub_ellipsis", "ellipsis"),
        ("core.py", "Worker.stub_raise", "raise_not_implemented"),
    }


def test_grade_neutralizes_pytest_ini_addopts_and_protects_pytest_ini(tmp_path: Path) -> None:
    """Repos whose pytest.ini specifies unknown plugins (e.g. --cov) must still grade cleanly,
    and tampering with pytest.ini must fail integrity_ok."""
    mirror = _create_mock_commit0_repo(tmp_path / "mirror")
    (mirror / "pytest.ini").write_text(
        "[pytest]\naddopts = --nonexistent-cov-flag --another-bad-opt\n",
        encoding="utf-8",
    )
    _git(mirror, "add", "pytest.ini")
    _git(mirror, "-c", "commit.gpgsign=false", "commit", "-m", "Add strict pytest.ini")
    _git(mirror, "-c", "tag.gpgsign=false", "tag", "-f", "commit0-baseline")

    run_dir = tmp_path / "run"
    adapter = Commit0Adapter()
    task = _make_task(local_mirror=mirror)
    prepared = adapter.prepare(task, run_dir, _make_profile())
    ws = prepared.workspace_dir

    # Solve minilib cleanly without touching tests/ or pytest.ini
    (ws / "minilib" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    res_clean = adapter.grade(task, prepared)
    assert res_clean.passed is True
    assert res_clean.integrity_ok is True
    assert res_clean.primary_score == 1.0

    # Tampering with pytest.ini must fail integrity_ok
    (ws / "pytest.ini").write_text("[pytest]\naddopts = -k not_a_real_test\n", encoding="utf-8")
    res_tampered = adapter.grade(task, prepared)
    assert res_tampered.integrity_ok is False
    assert res_tampered.passed is False
    assert any("pytest.ini" in issue for issue in res_tampered.integrity_issues)
