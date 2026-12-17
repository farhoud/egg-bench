"""Benchmark adapter registry."""

from __future__ import annotations

from egg_bench.adapters.base import BenchmarkAdapter
from egg_bench.adapters.commit0 import Commit0Adapter
from egg_bench.adapters.mle_bench import MleBenchAdapter
from egg_bench.adapters.terminal_bench import TerminalBenchAdapter

ADAPTERS: dict[str, type[BenchmarkAdapter]] = {
    "commit0": Commit0Adapter,
    "terminal_bench": TerminalBenchAdapter,
    "mle_bench": MleBenchAdapter,
}


def get_adapter(suite: str) -> BenchmarkAdapter:
    cls = ADAPTERS.get(suite)
    if cls is None:
        raise ValueError(f"Unknown benchmark suite '{suite}'. Registered: {sorted(ADAPTERS)}")
    return cls()
