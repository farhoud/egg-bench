"""Tests for isolated Docker Pi runtime, `.env` credential loading, and build context staging."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest
import yaml

from egg_bench.adapters.base import BenchmarkAdapter
from egg_bench.cli import main as cli_main
from egg_bench.config import load_profile, load_task, repo_root
from egg_bench.docker_runtime import (
    CONTAINER_EGG_MIND_BIN,
    CONTAINER_EGG_MIND_DIR,
    CONTAINER_PI_AGENT,
    CONTAINER_REGGIELLM_DIR,
    CONTAINER_SESSIONS,
    CONTAINER_SUBZERO_EXT,
    CONTAINER_WORKSPACE,
    build_docker_image,
    build_docker_pi_command,
    check_subzero_package_freshness,
    docker_user_args,
    dockerize_profile,
    egg_mind_image_tag,
    load_dotenv,
    parse_dotenv_text,
    prepare_isolated_pi_agent_dir,
    read_subzero_package_version,
    resolve_docker_extra_hosts,
    resolve_egg_mind_git_ref,
    resolve_runtime_env,
    rewrite_loopback_url_for_docker,
    stage_docker_build_context,
)
from egg_bench.models import AgentProfile, GradeResult, PreparedWorkspace, TaskSpec
from egg_bench.runner import execute_single_run, write_subzero_config


def test_parse_and_load_dotenv_and_reggiellm_alias(tmp_path: Path) -> None:
    parsed = parse_dotenv_text(
        """
        # Comment line
        export QOHERENT_API_KEY="sk-test-12345"
        QOHERENT_USER='bench-user'
        QOHERENT_BASE_URL=http://reggiellm:4000/v1 # inline comment
        EMPTY_VAL=
        """
    )
    assert parsed["QOHERENT_API_KEY"] == "sk-test-12345"
    assert parsed["QOHERENT_USER"] == "bench-user"
    assert parsed["QOHERENT_BASE_URL"] == "http://reggiellm:4000/v1"
    assert parsed["EMPTY_VAL"] == ""

    env_path = tmp_path / "custom.env"
    env_path.write_text("REGGIELLM_API_KEY=sk-alias-999\n", encoding="utf-8")
    loaded = load_dotenv(env_file=env_path)
    assert loaded["QOHERENT_API_KEY"] == "sk-alias-999"

    with pytest.raises(FileNotFoundError):
        load_dotenv(env_file=tmp_path / "missing.env")


def test_resolve_runtime_env_requires_reggiellm_key_for_qoherent_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k in ("QOHERENT_API_KEY", "REGGIELLM_API_KEY", "QOHERENT_BASE_URL"):
        monkeypatch.delenv(k, raising=False)

    prof = AgentProfile(name="vanilla", description="test", model="qoherent/big-long-context", runtime="docker")

    with pytest.raises(ValueError, match="Missing QOHERENT_API_KEY"):
        resolve_runtime_env(prof, root=tmp_path, require_key=True)

    # Providing .env in root resolves the key cleanly
    (tmp_path / ".env").write_text(
        "QOHERENT_API_KEY=sk-secret-abc\nQOHERENT_MODELS=all\n",
        encoding="utf-8",
    )
    resolved, forwarded = resolve_runtime_env(prof, root=tmp_path, require_key=True)
    assert resolved["QOHERENT_API_KEY"] == "sk-secret-abc"
    assert resolved["QOHERENT_MODELS"] == "all"
    assert resolved["REGGIELLM_PI_NO_OUTAGE_PROMPT"] == "1"
    assert resolved["REGGIELLM_PI_NO_UPDATE_CHECK"] == "1"
    assert "QOHERENT_API_KEY" in forwarded


def test_prepare_isolated_pi_agent_dir_never_copies_host_personal_files(tmp_path: Path) -> None:
    prof = load_profile("eggmind-spec", root=repo_root())
    pi_dir = prepare_isolated_pi_agent_dir(tmp_path / "pi-agent", prof, runtime="docker")

    # Only settings.json is created — zero auth.json, mcp.json, sessions/, skills/, personal plugins
    created_names = sorted(p.name for p in pi_dir.iterdir())
    assert created_names == ["settings.json"]

    settings = json.loads((pi_dir / "settings.json").read_text(encoding="utf-8"))
    assert settings["packages"] == [CONTAINER_REGGIELLM_DIR]
    assert settings["enableInstallTelemetry"] is False
    assert "compound-engineering-plugin" not in json.dumps(settings)
    assert "pi-ask-user" not in json.dumps(settings)
    assert "sigil" not in json.dumps(settings)


def test_dockerize_profile_and_build_docker_pi_command_never_exposes_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "sk-super-secret-reggiellm-key-do-not-log"
    monkeypatch.delenv("QOHERENT_API_KEY", raising=False)

    eggmind = load_profile("eggmind-spec", root=repo_root())
    vanilla = load_profile("vanilla", root=repo_root())
    task = load_task("commit0/minitorch", root=repo_root())

    assert eggmind.runtime == "docker"
    assert vanilla.runtime == "docker"

    # Dockerized subzero.yaml maps all skill paths into /opt/egg-mind/skills/...
    docker_prof = dockerize_profile(eggmind)
    assert docker_prof.extensions == [
        f"{CONTAINER_EGG_MIND_DIR}/extensions/pi/index.mjs",
        CONTAINER_SUBZERO_EXT,
    ]
    assert docker_prof.env["EGG_MIND_BIN"] == CONTAINER_EGG_MIND_BIN
    ws = tmp_path / "ws"
    ws.mkdir()
    sz_path = write_subzero_config(ws, docker_prof)
    assert sz_path is not None
    written_sz = yaml.safe_load(sz_path.read_text(encoding="utf-8"))
    assert written_sz["skills"]["egg-mind-explorer"] == f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-explorer"
    assert written_sz["skills"]["egg-mind-builder"] == f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-builder"
    assert written_sz["skills"]["egg-mind-critic"] == f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-critic"

    # Build docker command for eggmind-spec
    cmd, sub_env, cname = build_docker_pi_command(
        profile=eggmind,
        task=task,
        run_id="20261217_minitorch_eggmind-spec",
        workspace_dir=ws,
        session_dir=tmp_path / "sessions",
        pi_agent_dir=tmp_path / "pi-agent",
        prompt="Implement minitorch",
        docker_venv_dir=tmp_path / "docker-venv",
        runtime_env={"QOHERENT_API_KEY": secret_key, "QOHERENT_MODELS": "all"},
        forwarded_keys=["QOHERENT_API_KEY", "QOHERENT_MODELS"],
    )

    assert cname.startswith("egg-bench-")
    assert cmd[:4] == ["docker", "run", "--rm", "-i"]
    assert f"{ws.resolve()}:{CONTAINER_WORKSPACE}" in cmd
    assert f"{(tmp_path / 'sessions').resolve()}:{CONTAINER_SESSIONS}" in cmd
    assert f"{(tmp_path / 'pi-agent').resolve()}:{CONTAINER_PI_AGENT}" in cmd
    assert f"{(tmp_path / 'docker-venv').resolve()}:{CONTAINER_WORKSPACE}/.venv" in cmd
    assert "EGG_BENCH_BOOTSTRAP_VENV=1" in cmd

    # Secret MUST be passed by name (`-e QOHERENT_API_KEY`), NEVER as `QOHERENT_API_KEY=<secret>` in CLI args
    joined = " ".join(cmd)
    assert secret_key not in joined
    assert sub_env["QOHERENT_API_KEY"] == secret_key
    idx = cmd.index("QOHERENT_API_KEY")
    assert cmd[idx - 1] == "-e"

    # Inner pi command loads container egg-mind + subzero + coordinator skill, and gets EGG_MIND_* env
    assert f"{CONTAINER_EGG_MIND_DIR}/extensions/pi/index.mjs" in cmd
    assert CONTAINER_SUBZERO_EXT in cmd
    assert f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-coordinator" in cmd
    assert "--no-skills" not in cmd
    assert f"EGG_MIND_DIR={CONTAINER_EGG_MIND_DIR}" in cmd
    assert f"EGG_MIND_BIN={CONTAINER_EGG_MIND_BIN}" in cmd
    assert "EGG_BENCH_ISOLATE_VANILLA=1" not in cmd

    # Vanilla gets --no-skills, zero benchmark extensions, zero EGG_MIND_* env, and tmpfs masks
    v_cmd, _, _ = build_docker_pi_command(
        profile=vanilla,
        task=task,
        run_id="20261217_minitorch_vanilla",
        workspace_dir=ws,
        session_dir=tmp_path / "sessions",
        pi_agent_dir=tmp_path / "pi-agent",
        prompt="Implement minitorch",
        docker_venv_dir=tmp_path / "docker-venv",
        runtime_env={"QOHERENT_API_KEY": secret_key},
        forwarded_keys=["QOHERENT_API_KEY"],
    )
    assert "--no-skills" in v_cmd
    assert CONTAINER_SUBZERO_EXT not in v_cmd
    assert f"{CONTAINER_EGG_MIND_DIR}/extensions/pi/index.mjs" not in v_cmd
    assert not any(a.startswith("EGG_MIND_") or a.startswith("SUBZERO_") for a in v_cmd)
    assert "EGG_BENCH_ISOLATE_VANILLA=1" in v_cmd
    assert f"{CONTAINER_EGG_MIND_DIR}:ro,size=1m" in v_cmd
    assert "/opt/subzero:ro,size=1m" in v_cmd
    assert "/etc/egg-bench:ro,size=1m" in v_cmd


def test_stage_docker_build_context_and_cli_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_egg = tmp_path / "egg-mind"
    (fake_egg / "src").mkdir(parents=True)
    (fake_egg / "kernel").mkdir(parents=True)
    (fake_egg / "kernel" / "egg_mind.egg").write_text("; kernel\n", encoding="utf-8")
    (fake_egg / "Cargo.toml").write_text('[package]\nname = "egg_mind"\nversion = "0.1.0"\n', encoding="utf-8")
    (fake_egg / "Cargo.lock").write_text("", encoding="utf-8")
    (fake_egg / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    (fake_egg / "extensions" / "pi").mkdir(parents=True)
    (fake_egg / "extensions" / "pi" / "index.mjs").write_text("export default () => {};\n", encoding="utf-8")
    (fake_egg / "skills" / "egg-mind-coordinator").mkdir(parents=True)
    (fake_egg / "skills" / "egg-mind-coordinator" / "SKILL.md").write_text("# coord\n", encoding="utf-8")
    # target/ must NOT be copied into staging
    (fake_egg / "target" / "release").mkdir(parents=True)
    (fake_egg / "target" / "release" / "egg_mind").write_bytes(b"darwin-macho")

    fake_sz = tmp_path / "subzero" / "dist-pi-package"
    (fake_sz / "dist").mkdir(parents=True)
    (fake_sz / "package.json").write_text('{"name": "subzero-pi"}\n', encoding="utf-8")
    (fake_sz / "dist" / "pi-extension.js").write_text("// bundle\n", encoding="utf-8")

    monkeypatch.setenv("EGG_MIND_DIR", str(fake_egg))
    monkeypatch.setenv("SUBZERO_DIR", str(tmp_path / "subzero"))
    monkeypatch.delenv("SUBZERO_EXT", raising=False)

    staged = stage_docker_build_context(
        tmp_path / "ctx",
        root=repo_root(),
        use_local_reggiellm=False,
    )
    assert (staged / "Dockerfile").is_file()
    assert (staged / "entrypoint.sh").is_file()
    assert (staged / "egg-mind" / "Cargo.toml").is_file()
    assert (staged / "egg-mind" / "kernel" / "egg_mind.egg").is_file()
    assert (staged / "egg-mind" / "extensions" / "pi" / "index.mjs").is_file()
    assert (staged / "egg-mind" / "skills" / "egg-mind-coordinator" / "SKILL.md").is_file()
    assert not (staged / "egg-mind" / "target").exists()
    assert (staged / "subzero" / "dist-pi-package" / "dist" / "pi-extension.js").is_file()
    assert (staged / "reggiellm-pi" / ".keep").is_file()

    # CLI docker-build --dry-run succeeds cleanly
    rc = cli_main(["docker-build", "--no-local-reggiellm", "--dry-run"])
    assert rc == 0


def test_execute_single_run_docker_dry_run_writes_isolated_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QOHERENT_API_KEY", raising=False)

    class _DummyAdapter(BenchmarkAdapter):
        suite = "commit0"

        def prepare(self, task: TaskSpec, run_dir: Path, profile: AgentProfile) -> PreparedWorkspace:
            ws = run_dir / "workspace"
            ws.mkdir(parents=True, exist_ok=True)
            return PreparedWorkspace(task.id, self.suite, ws, run_dir, task.prompt)

        def grade(self, task: TaskSpec, prepared: PreparedWorkspace) -> GradeResult:
            return GradeResult(task.id, self.suite, True, 1.0, "pass")

    prof = load_profile("eggmind-spec", root=repo_root())
    task = load_task("commit0/minitorch", root=repo_root())
    res = execute_single_run(task, prof, tmp_path / "runs", dry_run=True, adapter=_DummyAdapter())

    run_dir = Path(res.run_dir)
    assert (run_dir / "pi-agent" / "settings.json").is_file()
    assert (run_dir / "workspace" / ".agents" / "subzero.yaml").is_file()
    sz = yaml.safe_load((run_dir / "workspace" / ".agents" / "subzero.yaml").read_text(encoding="utf-8"))
    assert sz["skills"]["egg-mind-builder"] == f"{CONTAINER_EGG_MIND_DIR}/skills/egg-mind-builder"
    assert res.command[:4] == ["docker", "run", "--rm", "-i"]
    assert any("runtime=docker" in n for n in res.notes)


def test_resolve_docker_extra_hosts_maps_host_dns_dynamically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_gethostbyname(name: str) -> str:
        mapping = {
            "reggiellm": "10.20.30.40",
            "qdash": "10.20.30.40",
            "custom-gw": "10.20.30.41",
        }
        if name in mapping:
            return mapping[name]
        raise OSError("unresolvable")

    monkeypatch.setattr("egg_bench.docker_runtime.socket.gethostbyname", _fake_gethostbyname)
    flags = resolve_docker_extra_hosts({"QOHERENT_BASE_URL": "http://custom-gw:4000/v1"})
    assert "--add-host=reggiellm:10.20.30.40" in flags
    assert "--add-host=qdash:10.20.30.40" in flags
    assert "--add-host=custom-gw:10.20.30.41" in flags
    assert not any("mahdash" in f for f in flags)


def test_linux_non_root_uid_mapping_and_loopback_rewrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("egg_bench.docker_runtime.os.getuid", lambda: 1000)
    monkeypatch.setattr("egg_bench.docker_runtime.os.getgid", lambda: 1000)
    assert docker_user_args(platform="linux") == ["--user", "1000:1000", "-e", "HOME=/tmp/bench-home"]
    assert docker_user_args(platform="darwin") == []

    # Loopback URLs rewrite to host.docker.internal in bridge mode, untouched in --network host
    assert (
        rewrite_loopback_url_for_docker("http://127.0.0.1:4000/v1", docker_network=None)
        == "http://host.docker.internal:4000/v1"
    )
    assert (
        rewrite_loopback_url_for_docker("http://localhost:4000/v1", docker_network="bridge")
        == "http://host.docker.internal:4000/v1"
    )
    assert (
        rewrite_loopback_url_for_docker("http://127.0.0.1:4000/v1", docker_network="host")
        == "http://127.0.0.1:4000/v1"
    )

    # On Linux + --network host: passes --user, omits --add-host, keeps loopback URL intact
    monkeypatch.setattr("egg_bench.docker_runtime.sys.platform", "linux")
    prof = load_profile("vanilla", root=repo_root())
    prof.docker_network = "host"
    task = load_task("commit0/minitorch", root=repo_root())
    cmd, sub_env, _ = build_docker_pi_command(
        profile=prof,
        task=task,
        run_id="linux-host-net",
        workspace_dir=tmp_path / "ws",
        session_dir=tmp_path / "sessions",
        pi_agent_dir=tmp_path / "pi-agent",
        prompt="hi",
        runtime_env={
            "QOHERENT_API_KEY": "sk-test",
            "QOHERENT_BASE_URL": "http://127.0.0.1:4000/v1",
        },
        forwarded_keys=["QOHERENT_API_KEY", "QOHERENT_BASE_URL"],
    )
    assert "--user" in cmd and "1000:1000" in cmd
    assert "--network" in cmd and "host" in cmd
    assert not any(a.startswith("--add-host=") for a in cmd)
    assert sub_env["QOHERENT_BASE_URL"] == "http://127.0.0.1:4000/v1"


def test_subzero_package_version_and_staleness_detection(tmp_path: Path) -> None:
    repo_dir = tmp_path / "subzero-repo"
    pkg_dir = repo_dir / "dist-pi-package"
    (pkg_dir / "dist").mkdir(parents=True)
    (repo_dir / "package.json").write_text('{"name": "subzero", "version": "0.2.0-preview.3"}\n', encoding="utf-8")
    (pkg_dir / "package.json").write_text('{"name": "subzero-pi", "version": "0.1.0-preview.1"}\n', encoding="utf-8")
    (pkg_dir / "dist" / "pi-extension.js").write_text("// old\n", encoding="utf-8")

    assert read_subzero_package_version(pkg_dir) == "0.1.0-preview.1"
    warn = check_subzero_package_freshness(pkg_dir)
    assert warn is not None and "0.1.0-preview.1" in warn and "0.2.0-preview.3" in warn

    # Once rebuilt to matching version, freshness check passes cleanly
    (pkg_dir / "package.json").write_text('{"name": "subzero-pi", "version": "0.2.0-preview.3"}\n', encoding="utf-8")
    assert read_subzero_package_version(pkg_dir) == "0.2.0-preview.3"
    assert check_subzero_package_freshness(pkg_dir) is None


def test_stage_and_tag_egg_mind_git_ref_without_mutating_working_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_egg = tmp_path / "egg-mind"
    (fake_egg / "src").mkdir(parents=True)
    (fake_egg / "kernel").mkdir(parents=True)
    (fake_egg / "extensions" / "pi").mkdir(parents=True)
    (fake_egg / "skills" / "egg-mind-coordinator").mkdir(parents=True)
    (fake_egg / "Cargo.toml").write_text('[package]\nname = "egg_mind"\nversion = "0.1.0"\n', encoding="utf-8")
    (fake_egg / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    (fake_egg / "kernel" / "egg_mind.egg").write_text("; kernel\n", encoding="utf-8")
    (fake_egg / "extensions" / "pi" / "index.mjs").write_text("export default () => {};\n", encoding="utf-8")
    (fake_egg / "skills" / "egg-mind-coordinator" / "SKILL.md").write_text("# main skill\n", encoding="utf-8")

    def _git(*args: str) -> None:
        subprocess.run(["git", "-C", str(fake_egg), *args], check=True, capture_output=True)

    _git("init", "-b", "main")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")
    _git("add", ".")
    _git("commit", "-m", "main commit")

    _git("checkout", "-b", "feat/lean-spec")
    (fake_egg / "skills" / "egg-mind-coordinator" / "SKILL.md").write_text("# feat lean skill\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "feat commit")

    # Switch back to main and leave an uncommitted dirty edit on main
    _git("checkout", "main")
    (fake_egg / "skills" / "egg-mind-coordinator" / "SKILL.md").write_text("# dirty main\n", encoding="utf-8")

    fake_sz = tmp_path / "subzero" / "dist-pi-package"
    (fake_sz / "dist").mkdir(parents=True)
    (fake_sz / "package.json").write_text('{"name": "subzero-pi", "version": "0.2.0-preview.3"}\n', encoding="utf-8")
    (fake_sz / "dist" / "pi-extension.js").write_text("// bundle\n", encoding="utf-8")

    monkeypatch.setenv("EGG_MIND_DIR", str(fake_egg))
    monkeypatch.setenv("SUBZERO_DIR", str(tmp_path / "subzero"))
    monkeypatch.delenv("SUBZERO_EXT", raising=False)

    info = resolve_egg_mind_git_ref(fake_egg, ref="feat/lean-spec")
    assert info["ref"] == "feat/lean-spec"
    assert info["dirty"] is False
    assert len(str(info["short_sha"])) == 7

    tag = egg_mind_image_tag("feat/lean-spec", str(info["sha"]))
    assert tag == f"egg-bench-agent:eggmind-feat-lean-spec-{info['short_sha']}"
    tag_with_sz = egg_mind_image_tag("feat/lean-spec", str(info["sha"]), subzero_sha="f3ec1b799999")
    assert tag_with_sz == f"egg-bench-agent:eggmind-feat-lean-spec-{info['short_sha']}-sz-f3ec1b7"

    # Staging from feat/lean-spec exports the branch content without touching dirty main!
    staged = stage_docker_build_context(
        tmp_path / "ctx_feat",
        root=repo_root(),
        use_local_reggiellm=False,
        egg_mind_ref="feat/lean-spec",
    )
    assert (staged / "egg-mind" / "skills" / "egg-mind-coordinator" / "SKILL.md").read_text(encoding="utf-8") == "# feat lean skill\n"
    assert (fake_egg / "skills" / "egg-mind-coordinator" / "SKILL.md").read_text(encoding="utf-8") == "# dirty main\n"

    # build_docker_image auto-tags with ref + sha in dry_run
    cmd = build_docker_image(
        use_local_reggiellm=False,
        dry_run=True,
        root=repo_root(),
        egg_mind_ref="feat/lean-spec",
    )
    assert tag in cmd
