# egg-bench

Automated, reproducible **A/B benchmark harness** for evaluating **Vanilla Pi** vs. **Pi + `egg-mind` + `subzero`** across three major long-horizon agent benchmarks:

- **Commit0** — full Python library generation from scratch (`minitorch`, `simpy`, `tinydb`, `parsel`, or any `commit-0/*` repo) with anti-cheat history stripping, 3-seed Hypothesis `pytest`, `mypy`, zero-test-tampering verification, and AST stub auditing.
- **Terminal-Bench 2.0 / Harbor** — Docker-isolated long-horizon CLI/systems tasks (`task.yaml` + `Dockerfile` + post-run hidden `tests/`), with task importer.
- **MLE-bench / Kaggle** — Data Science & ML competitions with strict train/hidden-label isolation, `submission.csv` validation, standard metrics (`roc_auc`, `log_loss`, `rmse`, `rmsle`, `accuracy`, `macro_f1`, `mae`), and official Bronze/Silver/Gold medal grading.

## Quickstart

```sh
cd egg-bench
uv sync --python 3.12

# List all configured agent profiles and benchmark tasks
uv run egg-bench list

# Run a single arm on a task
uv run egg-bench run --task commit0/minitorch --profile vanilla

# Run an automated A/B comparison sequentially (default `--max-parallel 1`, safe for local models)
uv run egg-bench ab --task commit0/minitorch --profiles vanilla eggmind-spec --max-parallel 1 --worker-parallel 1 --dry-run

# Scale up outer runs or inner subzero worker concurrency when capacity allows
uv run egg-bench ab --task commit0/minitorch --profiles vanilla eggmind-spec --max-parallel 2 --model-parallel qoherent/qwen3.8-flash-next=2

# Grade an existing workspace directly (e.g. a completed Commit0 branch)
uv run egg-bench grade --task commit0/minitorch --workspace ../minitorch-commit0

# Import a Terminal-Bench task folder or MLE-bench prepared directory
uv run egg-bench import-tb /path/to/terminal-bench/tasks/make-mips-interpreter
uv run egg-bench import-mle /path/to/mle-bench/data/spaceship-titanic --metric accuracy --direction max --bronze 0.78 --silver 0.80 --gold 0.81

# Regenerate a side-by-side Markdown/JSON scorecard for any completed runs
uv run egg-bench report runs/<run_id_a> runs/<run_id_b>
```

## Portability & Environment Variables

All shipped profiles and tasks use relative paths and POSIX `${VAR:-default}` templates — no machine-specific paths are hardcoded. If `egg-mind` and `subzero` are checked out as siblings alongside `egg-bench` (`../egg-mind`, `../subzero`), everything works out of the box with zero configuration. On any other layout or CI/GPU server, override via environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `EGG_MIND_DIR` | `../egg-mind` (relative to `egg-bench`) | Path to `egg-mind` checkout (`extensions/pi/index.mjs`, `skills/`) |
| `EGG_MIND_BIN` | `$EGG_MIND_DIR/target/release/egg_mind` or `egg_mind` on `PATH` | Path to compiled `egg_mind` binary |
| `SUBZERO_DIR` | `../subzero` (relative to `egg-bench`) | Path to `subzero` checkout |
| `SUBZERO_EXT` | Auto-discovered under `$SUBZERO_DIR` (`dist-pi-package/dist/pi-extension.js`, `spike-with-sigil/dist-pi-package/dist/pi-extension.js`, or `dist/pi-extension.js`) | Exact path to Subzero's Pi extension entrypoint |
| `MINITORCH_MIRROR` | `../minitorch-commit0` (falls back to cloning `repo_url` if absent) | Optional offline git mirror for `commit0/minitorch` |
| `EGG_BENCH_ROOT` | Auto-detected from package install location | Override root directory for `profiles/` and `tasks/` |

## Key Guardrails Built In
- **Zero-contamination isolation:** Every run gets a fresh isolated workspace (or Docker container) and dedicated `--session-dir`.
- **Anti-cheat verification:** Commit0 strips upstream `.git` remotes/history and verifies `tests/` is untouched; Terminal-Bench mounts `tests/` *only* during post-run grading; MLE-bench keeps `private/test_labels.csv` strictly outside the agent workspace.
- **Hard process-group timeouts:** Every Pi run executes in its own POSIX process group and kills the entire tree (`SIGTERM` → `SIGKILL`) on timeout so runaway workers cannot hang indefinitely.
- **Unattended user-input handling (`--user-input auto|cancel|tty`, `--max-auto-continues N`):** Excludes `ask_user*` tools, auto-responds to Pi RPC `extension_ui_request` prompts (`select`/`confirm`/`input`/`editor`) with zero deadlocks, and symmetrically recovers from transient API errors or premature confirmation questions while recording `ui_requests_handled` and `auto_continues_used` in `result.json`.
- **Honest full token accounting:** Telemetry automatically sums the main Pi session **plus** all `.agents/subzero/sessions/*.jsonl` worker sessions (`input`, `cacheRead`, `output`, `totalTokens`, wall/active time, compactions, tool errors, and `egg-mind` state).

## Layout

```text
egg-bench/
├── profiles/                   # Agent arm configs (vanilla, eggmind, eggmind-spec)
├── tasks/
│   ├── commit0/                # minitorch, simpy, tinydb, parsel
│   ├── terminal_bench/         # Terminal-Bench 2.0 / Harbor task specs
│   └── mle_bench/              # MLE-bench / Kaggle task specs
├── src/egg_bench/
│   ├── cli.py                  # CLI entrypoint
│   ├── models.py               # Typed schemas for profiles, tasks, grades, telemetry
│   ├── config.py               # YAML loader & validator
│   ├── runner.py               # Headless Pi runner (print / rpc) + process-group timeout
│   ├── telemetry.py            # Unified Pi + subzero + egg-mind telemetry parser
│   ├── reporting.py            # A/B Markdown + JSON scorecard generator
│   └── adapters/               # commit0.py, terminal_bench.py, mle_bench.py
└── tests/                      # Full pytest suite
```
