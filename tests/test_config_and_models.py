"""Tests for YAML configuration loading, validation, and domain models."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from egg_bench.config import (
    VALID_LAUNCH_MODES,
    VALID_SUITES,
    default_path_vars,
    expand_template,
    format_duration_limit,
    list_profiles,
    list_tasks,
    load_profile,
    load_task,
    parse_duration_sec,
    repo_root,
)
from egg_bench.models import GradeResult, SessionStats, TelemetrySummary, TokenUsage
from egg_bench.runner import write_subzero_config


def test_all_shipped_profiles_load_and_validate() -> None:
    root = repo_root()
    profiles = list_profiles(root=root)
    names = {p.name for p in profiles}
    assert {"vanilla", "eggmind", "eggmind-spec"}.issubset(names)

    for profile in profiles:
        assert profile.name
        assert profile.launch_mode in VALID_LAUNCH_MODES
        assert profile.timeout_sec >= 0
        assert profile.idle_timeout_sec >= 0
        if profile.worker_parallel is not None:
            assert profile.worker_parallel >= 1
        for k, v in profile.model_parallel.items():
            assert k
            assert v >= 1
        # Reload by short name
        reloaded = load_profile(profile.name, root=root)
        assert reloaded.name == profile.name
        assert reloaded.model == profile.model

    vanilla = load_profile("vanilla", root=root)
    assert vanilla.launch_mode == "rpc"
    assert vanilla.user_input_policy == "auto"
    assert vanilla.max_auto_continues == 5
    assert "ask_user*" in vanilla.exclude_tools
    assert vanilla.subzero_yaml is None

    eggmind = load_profile("eggmind", root=root)
    assert eggmind.launch_mode == "rpc"
    assert eggmind.worker_parallel == 1
    assert eggmind.subzero_yaml is not None
    assert "agents" in eggmind.subzero_yaml


def test_all_shipped_tasks_load_and_validate() -> None:
    root = repo_root()
    tasks = list_tasks(root=root)
    ids = {t.id for t in tasks}
    assert {
        "commit0/minitorch",
        "commit0/simpy",
        "commit0/tinydb",
        "commit0/parsel",
        "terminal_bench/make-mips-interpreter",
        "mle_bench/spaceship-titanic",
    }.issubset(ids)

    for task in tasks:
        assert task.suite in VALID_SUITES
        assert task.prompt.strip()
        assert task.timeout_sec >= 0
        reloaded = load_task(task.id, root=root)
        assert reloaded.id == task.id
        assert reloaded.suite == task.suite

    for suite in VALID_SUITES:
        filtered = list_tasks(root=root, suite=suite)
        assert filtered
        assert all(t.suite == suite for t in filtered)


def test_invalid_profile_and_task_configs_raise(tmp_path: Path) -> None:
    bad_mode = tmp_path / "bad_mode.yaml"
    bad_mode.write_text(yaml.safe_dump({"name": "bad", "launch_mode": "invalid"}), encoding="utf-8")
    with pytest.raises(ValueError, match="launch_mode"):
        load_profile(str(bad_mode))

    bad_wp = tmp_path / "bad_wp.yaml"
    bad_wp.write_text(yaml.safe_dump({"name": "bad", "worker_parallel": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="worker_parallel"):
        load_profile(str(bad_wp))

    bad_mp = tmp_path / "bad_mp.yaml"
    bad_mp.write_text(
        yaml.safe_dump({"name": "bad", "model_parallel": {"m": 0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="model_parallel"):
        load_profile(str(bad_mp))

    bad_task = tmp_path / "bad_task.yaml"
    bad_task.write_text(
        yaml.safe_dump({"id": "commit0/x", "suite": "commit0", "prompt": "   "}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt"):
        load_task(str(bad_task))

    with pytest.raises(FileNotFoundError):
        load_profile("nonexistent_profile_xyz", root=tmp_path)

    with pytest.raises(FileNotFoundError):
        load_task("commit0/nonexistent_task_xyz", root=tmp_path)


def test_token_usage_add_and_serialization() -> None:
    a = TokenUsage(
        input_tokens=100,
        cache_read_tokens=500,
        cache_write_tokens=50,
        output_tokens=200,
        total_tokens=850,
        cost_usd=0.015,
    )
    b = TokenUsage(
        input_tokens=25,
        cache_read_tokens=100,
        cache_write_tokens=10,
        output_tokens=40,
        total_tokens=175,
        cost_usd=0.005,
    )
    a.add(b)
    assert a.input_tokens == 125
    assert a.cache_read_tokens == 600
    assert a.cache_write_tokens == 60
    assert a.output_tokens == 240
    assert a.total_tokens == 1025
    assert pytest.approx(a.cost_usd, rel=1e-6) == 0.02

    summary = TelemetrySummary(main=SessionStats(usage=a), grand_total_usage=a)
    d = summary.to_dict()
    assert d["grand_total_usage"]["total_tokens"] == 1025

    grade = GradeResult(
        task_id="commit0/tinydb",
        suite="commit0",
        passed=True,
        primary_score=1.0,
        primary_metric_name="pass_rate",
    )
    assert grade.to_dict()["passed"] is True


def test_portable_template_expansion_and_env_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bench = tmp_path / "egg-bench"
    fake_egg = tmp_path / "egg-mind"
    fake_subzero = tmp_path / "subzero"
    fake_ext = fake_subzero / "dist-pi-package" / "dist" / "pi-extension.js"
    fake_ext.parent.mkdir(parents=True)
    fake_ext.write_text("// stub\n", encoding="utf-8")
    fake_bench.mkdir()
    fake_egg.mkdir()

    for var in ("EGG_BENCH_ROOT", "EGG_MIND_DIR", "EGG_MIND_BIN", "SUBZERO_DIR", "SUBZERO_EXT", "MINITORCH_MIRROR"):
        monkeypatch.delenv(var, raising=False)

    # 1) Sibling discovery works with zero env vars
    vars_map = default_path_vars(root=fake_bench)
    assert Path(vars_map["EGG_MIND_DIR"]) == fake_egg.resolve()
    assert Path(vars_map["SUBZERO_EXT"]) == fake_ext.resolve()
    assert expand_template("${MINITORCH_MIRROR:-../minitorch-commit0}", vars_map) == "../minitorch-commit0"

    # 2) Explicit env overrides take precedence for profiles and tasks
    custom_egg = tmp_path / "custom-egg-mind"
    custom_bin = tmp_path / "bin" / "egg_mind"
    custom_ext = tmp_path / "custom-subzero" / "pi-extension.js"
    custom_mirror = tmp_path / "mirrors" / "minitorch"
    monkeypatch.setenv("EGG_MIND_DIR", str(custom_egg))
    monkeypatch.setenv("EGG_MIND_BIN", str(custom_bin))
    monkeypatch.setenv("SUBZERO_EXT", str(custom_ext))
    monkeypatch.setenv("MINITORCH_MIRROR", str(custom_mirror))

    eggmind = load_profile("eggmind", root=repo_root())
    assert Path(eggmind.extensions[0]) == (custom_egg / "extensions" / "pi" / "index.mjs").resolve()
    assert Path(eggmind.extensions[1]) == custom_ext.resolve()
    assert Path(eggmind.env["EGG_MIND_BIN"]) == custom_bin.resolve()
    assert eggmind.subzero_yaml is not None
    assert Path(eggmind.subzero_yaml["skills"]["egg-mind-builder"]) == (
        custom_egg / "skills" / "egg-mind-builder"
    ).resolve()

    # Materialized .agents/subzero.yaml preserves resolved skill paths
    ws = tmp_path / "ws"
    ws.mkdir()
    sz_path = write_subzero_config(ws, eggmind)
    assert sz_path is not None
    written = yaml.safe_load(sz_path.read_text(encoding="utf-8"))
    assert Path(written["skills"]["egg-mind-critic"]) == (custom_egg / "skills" / "egg-mind-critic").resolve()

    task = load_task("commit0/minitorch", root=repo_root())
    assert Path(task.raw["local_mirror"]) == custom_mirror.resolve()


def test_no_hardcoded_personal_paths_in_repo() -> None:
    root = repo_root()
    targets = [
        root / "README.md",
        root / "pyproject.toml",
        root / ".env.example",
        *(root / "docker").rglob("*"),
        *(root / "profiles").rglob("*.yaml"),
        *(root / "tasks").rglob("*.yaml"),
        *(root / "src").rglob("*.py"),
    ]
    offenders: list[str] = []
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if "/Users/" in line or "/home/" in line:
                offenders.append(f"{path.relative_to(root)}:{lineno}: {line.strip()}")
    assert not offenders, "Hardcoded personal paths found:\n" + "\n".join(offenders)


def test_parse_duration_sec_and_formatting() -> None:
    assert parse_duration_sec(0) == 0
    assert parse_duration_sec("0") == 0
    assert parse_duration_sec("none") == 0
    assert parse_duration_sec("unlimited") == 0
    assert parse_duration_sec("off") == 0
    assert parse_duration_sec(None) == 0
    assert parse_duration_sec("3600") == 3600
    assert parse_duration_sec("30s") == 30
    assert parse_duration_sec("45m") == 2700
    assert parse_duration_sec("48h") == 172800
    assert parse_duration_sec("3d") == 259200
    assert parse_duration_sec("1w") == 604800
    assert parse_duration_sec("1d12h") == 129600
    assert parse_duration_sec("2h30m") == 9000

    assert format_duration_limit(0) == "unlimited"
    assert format_duration_limit(259200) == "3d"
    assert format_duration_limit(7200) == "2h"
    assert format_duration_limit(1800) == "30m"
    assert format_duration_limit(45) == "45s"

    with pytest.raises(ValueError, match=">= 0"):
        parse_duration_sec(-1)
    with pytest.raises(ValueError, match="Invalid"):
        parse_duration_sec("3x")
    with pytest.raises(ValueError, match="boolean"):
        parse_duration_sec(True)
