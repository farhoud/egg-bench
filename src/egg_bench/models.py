"""Typed domain models for egg-bench profiles, tasks, telemetry, grades, and runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AgentProfile:
    name: str
    description: str
    model: str = "qoherent/big-moe"
    thinking: str = "high"
    launch_mode: str = "print"  # "print" | "rpc"
    no_extensions: bool = False
    no_mcp: bool = True
    extensions: list[str] = field(default_factory=list)
    timeout_sec: int = 0  # 0 = unlimited wall-clock time
    idle_timeout_sec: int = 0  # 0 = disabled; >0 kills after N seconds of zero activity
    extra_pi_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    # Optional per-model concurrency limits written to `.agents/subzero.yaml` under `models.parallel`
    model_parallel: dict[str, int] = field(default_factory=dict)
    # Optional convenience cap applied to the profile's model (and any models in subzero_yaml)
    worker_parallel: int | None = None
    # Non-interactive user-input handling: "auto" | "cancel" | "tty"
    user_input_policy: str = "auto"
    max_auto_continues: int = 5
    exclude_tools: list[str] = field(default_factory=lambda: ["ask_user*"])
    autonomous_directive: bool = True
    # Execution runtime: "docker" (isolated container) or "host"
    runtime: str = "host"
    docker_image: str = "egg-bench-agent:latest"
    docker_network: str | None = None
    env_file: str | None = None
    docker_env: dict[str, str] = field(default_factory=dict)
    egg_mind_ref: str | None = None
    subzero_yaml: dict[str, Any] | None = None
    prompt_prefix: str = ""
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSpec:
    id: str
    suite: str  # "commit0" | "terminal_bench" | "mle_bench"
    description: str
    prompt: str
    timeout_sec: int = 0  # 0 = unlimited wall-clock time
    raw: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteEntry:
    task: str
    profiles: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkSuiteSpec:
    name: str
    description: str
    entries: list[SuiteEntry] = field(default_factory=list)
    compare_to: str | None = None  # None | "latest" | explicit dir
    reference_profile: str | None = None  # e.g. "vanilla" for side-by-side reference delta without re-running
    reuse_profiles: list[str] = field(default_factory=list)  # profiles that reuse cached passing runs when unchanged
    max_parallel: int = 1
    model_parallel: dict[str, int] = field(default_factory=dict)
    worker_parallel: int | None = None
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreparedWorkspace:
    task_id: str
    suite: str
    workspace_dir: Path
    run_dir: Path
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenUsage:
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.cost_usd += other.cost_usd

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SessionStats:
    session_files: int = 0
    user_turns: int = 0
    assistant_turns: int = 0
    compactions: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    egg_tool_calls: int = 0
    egg_tool_errors: int = 0
    wall_sec: float = 0.0
    usage: TokenUsage = field(default_factory=TokenUsage)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetrySummary:
    main: SessionStats = field(default_factory=SessionStats)
    workers: SessionStats = field(default_factory=SessionStats)
    worker_count: int = 0
    worker_roles: dict[str, int] = field(default_factory=dict)
    worker_statuses: dict[str, int] = field(default_factory=dict)
    grand_total_usage: TokenUsage = field(default_factory=TokenUsage)
    egg_root_status: str | None = None
    egg_hazards: str | None = None
    egg_events: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GradeResult:
    task_id: str
    suite: str
    passed: bool
    primary_score: float  # Normalized 0.0..1.0 (or metric value for MLE-bench)
    primary_metric_name: str
    integrity_ok: bool = True
    integrity_issues: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    run_id: str
    task_id: str
    suite: str
    profile: str
    started_at: str
    finished_at: str
    wall_sec: float
    exit_code: int
    timed_out: bool
    workspace_dir: str
    run_dir: str
    grade: GradeResult
    telemetry: TelemetrySummary
    command: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ui_requests_handled: int = 0
    auto_continues_used: int = 0
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
