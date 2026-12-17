"""Base contract for benchmark suite adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from egg_bench.models import AgentProfile, GradeResult, PreparedWorkspace, TaskSpec


class BenchmarkAdapter(ABC):
    """Abstract adapter for preparing, executing, and grading a benchmark task."""

    suite: str

    @abstractmethod
    def prepare(
        self,
        task: TaskSpec,
        run_dir: Path,
        profile: AgentProfile,
    ) -> PreparedWorkspace:
        """Create an isolated workspace for the task with zero solution/test-label leaks."""

    @abstractmethod
    def grade(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
    ) -> GradeResult:
        """Independently grade the workspace and verify anti-cheat integrity."""

    def cleanup(self, prepared: PreparedWorkspace) -> None:
        """Optional hook to tear down containers or temporary resources after grading."""
        return None

    def supports_host_pi(self) -> bool:
        """Return True if the Pi agent runs directly on the host inside `prepared.workspace_dir`."""
        return True

    def execute_agent(
        self,
        task: TaskSpec,
        prepared: PreparedWorkspace,
        profile: AgentProfile,
        timeout_sec: int,
        dry_run: bool = False,
    ) -> dict[str, Any] | None:
        """Optional override when the adapter runs Pi inside a container (e.g. Terminal-Bench)."""
        return None
