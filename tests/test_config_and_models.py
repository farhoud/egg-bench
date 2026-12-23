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
    list_suites,
    list_tasks,
    load_profile,
    load_suite,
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
    assert {"vanilla", "eggmind", "eggmind-spec", "eggmind-spec-matched"}.issubset(names)

    for profile in profiles:
        assert profile.name
        assert profile.launch_mode in VALID_LAUNCH_MODES
        assert profile.timeout_sec >= 0
        assert profile.idle_timeout_sec >= 600, (
            f"{profile.name} should enable a default parent idle_timeout_sec (>= 600s) against hung bash calls"
        )
        if profile.worker_parallel is not None:
            assert profile.worker_parallel >= 1
        for k, v in profile.model_parallel.items():
            assert k
            assert v >= 1
        if profile.subzero_yaml is not None:
            # Subzero 0.2.0-preview.3+: explicit heartbeat and per-agent containment guardrails
            await_cfg = profile.subzero_yaml.get("await") or {}
            assert int(await_cfg.get("heartbeat", 0)) >= 60, (
                f"{profile.name}.subzero_yaml.await.heartbeat must be configured (>= 60s)"
            )
            # Workers must never be granted `egg_next_step` (coordinator-only) and must have runaway caps
            agents = profile.subzero_yaml.get("agents") or {}
            for agent_name, agent_cfg in agents.items():
                tools = agent_cfg.get("tools") or []
                assert "egg_next_step" not in tools, (
                    f"{profile.name}.{agent_name} must not expose coordinator-only egg_next_step"
                )
                assert int(agent_cfg.get("idle_timeout", 0)) > 0, (
                    f"{profile.name}.{agent_name} must set positive idle_timeout"
                )
                assert int(agent_cfg.get("max_turns", 0)) > 0, (
                    f"{profile.name}.{agent_name} must set positive max_turns"
                )
                assert int(agent_cfg.get("max_tokens", 0)) > 0, (
                    f"{profile.name}.{agent_name} must set positive max_tokens"
                )
            # Every model_parallel key must correspond to profile.model or a declared tier model
            tiers = (profile.subzero_yaml.get("models") or {}).get("tiers") or {}
            declared_models = {profile.model} | {
                str(cfg["model"]) for cfg in tiers.values() if isinstance(cfg, dict) and cfg.get("model")
            }
            for mp_model in profile.model_parallel:
                assert mp_model in declared_models, (
                    f"{profile.name}.model_parallel has stale undeclared model {mp_model!r}"
                )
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
    assert eggmind.worker_parallel is None
    assert eggmind.model_parallel == {
        "qoherent/big-moe": 1,
        "qoherent/qwen3.8-flash-next": 3,
    }
    assert eggmind.subzero_yaml is not None
    assert "agents" in eggmind.subzero_yaml

    matched = load_profile("eggmind-spec-matched", root=root)
    assert matched.model == vanilla.model
    assert matched.worker_parallel is None
    assert matched.model_parallel == {"qoherent/big-moe": 1}
    assert matched.subzero_yaml is not None
    assert matched.subzero_yaml["agents"]["builder"]["tier"] == "large"
    assert matched.subzero_yaml["agents"]["critic"]["tier"] == "large"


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
        # Shared task prompts must stay profile-neutral (never hint at egg-mind/subzero to vanilla arms!)
        lower_prompt = task.prompt.lower()
        assert "egg-mind" not in lower_prompt and "egg_verify" not in lower_prompt and "subzero" not in lower_prompt, (
            f"Task {task.id} prompt leaks egg-mind/subzero hint into shared task prompt"
        )
        reloaded = load_task(task.id, root=root)
        assert reloaded.id == task.id
        assert reloaded.suite == task.suite

    for suite in VALID_SUITES:
        filtered = list_tasks(root=root, suite=suite)
        assert filtered
        assert all(t.suite == suite for t in filtered)

    suites = list_suites(root=root)
    suite_names = {s.name for s in suites}
    assert {"regression", "full-ab"}.issubset(suite_names)
    reg = load_suite("regression", root=root)
    assert reg.compare_to == "latest"
    assert reg.reference_profile == "vanilla"
    assert reg.reuse_profiles == []
    full_ab = load_suite("full-ab", root=root)
    assert full_ab.reference_profile == "vanilla"
    assert "vanilla" in full_ab.reuse_profiles
    for suite_spec in suites:
        assert suite_spec.entries
        reloaded = load_suite(suite_spec.name, root=root)
        assert reloaded.name == suite_spec.name
        for entry in reloaded.entries:
            assert load_task(entry.task, root=root).id == entry.task
            for pname in entry.profiles:
                assert load_profile(pname, root=root).name == pname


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

    for var in (
        "EGG_BENCH_ROOT",
        "EGG_MIND_DIR",
        "EGG_MIND_BIN",
        "SUBZERO_DIR",
        "SUBZERO_EXT",
        "MINITORCH_MIRROR",
        "MLE_BENCH_DATA_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1) Sibling discovery works with zero env vars
    vars_map = default_path_vars(root=fake_bench)
    assert Path(vars_map["EGG_MIND_DIR"]) == fake_egg.resolve()
    assert Path(vars_map["SUBZERO_EXT"]) == fake_ext.resolve()
    assert Path(vars_map["MLE_BENCH_DATA_DIR"]) == (fake_bench / ".cache" / "mle-bench").resolve()
    assert expand_template("${MINITORCH_MIRROR:-../minitorch-commit0}", vars_map) == "../minitorch-commit0"

    # 2) Explicit env overrides take precedence for profiles and tasks
    custom_egg = tmp_path / "custom-egg-mind"
    custom_bin = tmp_path / "bin" / "egg_mind"
    custom_ext = tmp_path / "custom-subzero" / "pi-extension.js"
    custom_mirror = tmp_path / "mirrors" / "minitorch"
    custom_mle = tmp_path / "custom-mle-cache"
    monkeypatch.setenv("EGG_MIND_DIR", str(custom_egg))
    monkeypatch.setenv("EGG_MIND_BIN", str(custom_bin))
    monkeypatch.setenv("SUBZERO_EXT", str(custom_ext))
    monkeypatch.setenv("MINITORCH_MIRROR", str(custom_mirror))
    monkeypatch.setenv("MLE_BENCH_DATA_DIR", str(custom_mle))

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

    mle_task = load_task("mle_bench/spaceship-titanic", root=repo_root())
    assert Path(mle_task.raw["data_dir"]) == (custom_mle / "spaceship-titanic").resolve()
    assert mle_task.raw["auto_prepare"] is True


def test_no_hardcoded_personal_paths_in_repo() -> None:
    root = repo_root()
    targets = [
        root / "README.md",
        root / "pyproject.toml",
        root / ".env.example",
        *(root / "docker").rglob("*"),
        *(root / "profiles").rglob("*.yaml"),
        *(root / "suites").rglob("*.yaml"),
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
