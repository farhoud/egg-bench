# egg-bench

Automated, reproducible **A/B benchmark harness** for evaluating **Vanilla Pi** vs. **Pi + `egg-mind` + `subzero`** across three major long-horizon agent benchmarks:

- **Commit0** — full Python library generation from scratch (`minitorch`, `simpy`, `tinydb`, `parsel`, or any `commit-0/*` repo) with anti-cheat history stripping, 3-seed Hypothesis `pytest`, `mypy`, zero-test-tampering verification, and AST stub auditing.
- **Terminal-Bench 2.0 / Harbor** — Docker-isolated long-horizon CLI/systems tasks (`task.yaml` + `Dockerfile` + post-run hidden `tests/`), with task importer.
- **MLE-bench / Kaggle** — Data Science & ML competitions with strict train/hidden-label isolation, `submission.csv` validation, standard metrics (`roc_auc`, `log_loss`, `rmse`, `rmsle`, `accuracy`, `macro_f1`, `mae`), and official Bronze/Silver/Gold medal grading.

## Quickstart (Isolated Docker Runtime)

All shipped profiles run Pi inside an isolated Docker container (`runtime: docker`) so your personal `~/.pi/agent` (plugins, MCPs, skills, sessions) is **never** touched or mixed into benchmark runs. The only credential required is your ReggiLLM API key in a gitignored `.env` file:

```sh
cd egg-bench
uv sync --python 3.12

# 1. Configure ONLY your ReggiLLM key in `.env` (gitignored)
cp .env.example .env
# Edit .env and set: QOHERENT_API_KEY=<your-reggiellm-key>

# 2. Build the isolated agent image once (bundles Pi + reggiellm-pi + Linux egg_mind + subzero)
uv run egg-bench docker-build

# 3. List all configured agent profiles and benchmark tasks
uv run egg-bench list

# 4. Run a single isolated arm in Docker
uv run egg-bench run --task commit0/minitorch --profile vanilla

# 5. Run an automated A/B comparison sequentially (default `--max-parallel 1`, safe for local models)
uv run egg-bench ab --task commit0/minitorch --profiles vanilla eggmind-spec --max-parallel 1 --worker-parallel 1 --dry-run

# Scale up outer runs or inner subzero worker concurrency when capacity allows
uv run egg-bench ab --task commit0/minitorch --profiles vanilla eggmind-spec --max-parallel 2 --model-parallel qoherent/qwen3.8-flash-next=2

# Optional: run directly on host (still isolated into `<run_dir>/pi-agent`)
uv run egg-bench run --task commit0/minitorch --profile vanilla --runtime host

# Grade an existing workspace directly (e.g. a completed Commit0 branch)
uv run egg-bench grade --task commit0/minitorch --workspace ../minitorch-commit0

# Prepare an MLE-bench competition automatically (uses mlebench CLI or Kaggle API + deterministic split)
uv run egg-bench prepare-mle mle_bench/spaceship-titanic
# Or prepare from a browser-downloaded Kaggle zip (no API key needed) / offline synthetic data
uv run egg-bench prepare-mle mle_bench/spaceship-titanic --from-zip /path/to/spaceship-titanic.zip
uv run egg-bench prepare-mle mle_bench/spaceship-titanic --source synthetic

# Import a Terminal-Bench task folder or existing MLE-bench prepared directory
uv run egg-bench import-tb /path/to/terminal-bench/tasks/make-mips-interpreter
uv run egg-bench import-mle /path/to/mle-bench/data/spaceship-titanic --metric accuracy --direction max --bronze 0.78 --silver 0.80 --gold 0.81

# Regenerate a side-by-side Markdown/JSON scorecard for any completed runs
uv run egg-bench report runs/<run_id_a> runs/<run_id_b>

# Validate an egg-mind feature branch across ALL 4 benchmarks in one command
# (auto-compares each task to latest egg-mind baseline + pinned/cached vanilla reference with zero vanilla re-runs!)
uv run egg-bench suite regression --egg-mind-ref feat/lean-post-pass-and-timing --model-parallel qoherent/qwen3.8-flash-next=3

# Full Vanilla vs EggMind A/B suite (automatically reuses cached passing vanilla runs when model/thinking are unchanged; pass --no-cache to force fresh vanilla runs)
uv run egg-bench suite full-ab

# Pin a known-good run (e.g. a clean passing vanilla run) as the canonical reference in runs/baselines.yaml
uv run egg-bench pin runs/<vanilla_run_id>
uv run egg-bench pin --list

# Single-task A/B reusing cached passing vanilla (only runs egg-mind!)
uv run egg-bench ab --task terminal_bench/make-mips-interpreter --profiles vanilla eggmind-spec --reuse-vanilla --egg-mind-ref feat/lean-post-pass-and-timing

# Validate a single benchmark off an egg-mind feature branch
uv run egg-bench run --task commit0/tinydb --profile eggmind-spec --egg-mind-ref feat/lean-post-pass-and-timing --compare-to latest

# Or compare two egg-mind branches head-to-head on the same profile
uv run egg-bench ab --task commit0/tinydb --profiles eggmind-spec --egg-mind-refs main feat/lean-post-pass-and-timing

# Compare any two completed runs with explicit regression detection & percentage deltas
uv run egg-bench compare runs/<baseline_run> runs/<candidate_run> --fail-on-regression
```

## Isolated Docker Architecture

- **Zero host Pi mixing:** Every run synthesizes a sterile `<run_dir>/pi-agent/settings.json` mounted at `/pi-agent` (`PI_CODING_AGENT_DIR=/pi-agent`) with **only** `/opt/reggiellm-pi` enabled — personal plugins (`compound-engineering-plugin`, `pi-ask-user`, `sigil-v2`), `mcp.json`, personal `skills/`, and `sessions/` are never mounted or copied.
- **Zero secrets in images or logs:** `egg-bench docker-build` fetches `reggiellm-pi` from `http://qdash/release.json` (or stages a local copy) with zero keys baked in; at runtime, `QOHERENT_API_KEY` from `.env` is forwarded via `-e QOHERENT_API_KEY` (process-env inheritance) so the key never appears in `result.json`, `pi.log`, or CLI arguments.
- **Cross-OS `.venv` isolation:** When running on macOS hosts, the container mounts a separate `<run_dir>/docker-venv` over `/workspace/.venv` (backed by a shared `egg-bench-uv-cache` volume) so Linux tests inside the container and macOS grading on the host never collide.
- **Full RPC + timeout support:** `docker run --rm -i` streams Pi `--mode rpc` stdin/stdout directly into `egg-bench`'s `extension_ui_request` handler and auto-continue controller, and hard timeouts force-remove (`docker rm -f`) the container.
- **Terminal-Bench overlay support:** For Terminal-Bench 2.0 / Harbor tasks, `egg-bench` builds the task's untouched `Dockerfile` first and then layers a lightweight overlay from `egg-bench-agent:latest` (`/opt/egg-bench-pi`, static `egg_mind`, `/opt/egg-mind`, `/opt/subzero`, `/opt/reggiellm-pi`, `/root/.agents/subzero.yaml`) — preserving the task's own OS, Node, Python, and system packages while running the same isolated `/pi-agent`, `.env` key forwarding, RPC loop, and post-run worker telemetry export.
- **macOS & Linux parity:** Works natively on both macOS (`arm64`) and Linux (`amd64` / `arm64`). On Linux, Commit0 and MLE-bench containers run as your host `--user UID:GID` (with writable `HOME=/tmp/bench-home` and world-readable `/opt` + `/etc/egg-bench`) so bind-mounted workspaces and session logs are never left root-owned; Terminal-Bench containers keep `root` as tasks expect and `chown` bind-mounted logs back to your host UID automatically. Use `--docker-network host` on Linux if your gateway lives on host loopback or custom routes.

## Portability & Environment Variables

All shipped profiles and tasks use relative paths and POSIX `${VAR:-default}` templates — no machine-specific paths are hardcoded. If `egg-mind` and `subzero` are checked out as siblings alongside `egg-bench` (`../egg-mind`, `../subzero`), everything works out of the box with zero configuration. On any other layout or CI/GPU server, override via environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `EGG_MIND_DIR` | `../egg-mind` (relative to `egg-bench`) | Path to `egg-mind` checkout (`extensions/pi/index.mjs`, `skills/`) |
| `EGG_MIND_BIN` | `$EGG_MIND_DIR/target/release/egg_mind` or `egg_mind` on `PATH` | Path to compiled `egg_mind` binary |
| `SUBZERO_DIR` | `../subzero` (relative to `egg-bench`) | Path to `subzero` checkout |
| `SUBZERO_EXT` | Auto-discovered under `$SUBZERO_DIR` (`dist-pi-package/dist/pi-extension.js`, `spike-with-sigil/dist-pi-package/dist/pi-extension.js`, or `dist/pi-extension.js`) | Exact path to Subzero's Pi extension entrypoint |
| `MINITORCH_MIRROR` | `../minitorch-commit0` (falls back to cloning `repo_url` if absent) | Optional offline git mirror for `commit0/minitorch` |
| `MLE_BENCH_DATA_DIR` | `.cache/mle-bench` (gitignored, relative to `egg-bench`) | Local cache directory for auto-prepared MLE-bench datasets |
| `EGG_BENCH_ROOT` | Auto-detected from package install location | Override root directory for `profiles/` and `tasks/` |

## Key Guardrails Built In
- **Zero-contamination isolation:** Every run gets a fresh isolated workspace (or Docker container) and dedicated `--session-dir`.
- **Anti-cheat verification:** Commit0 strips upstream `.git` remotes/history and verifies `tests/` is untouched; Terminal-Bench mounts `tests/` *only* during post-run grading; MLE-bench keeps `private/test_labels.csv` strictly outside the agent workspace.
- **Multi-day local-model timeouts (`--timeout`, `--idle-timeout`):** Shipped profiles and tasks default to `timeout_sec: 0` (unlimited wall-clock time) so slow local models can run for days without being cut off. Pass human-friendly durations whenever you want bounds (e.g. `--timeout 3d`, `--timeout 48h`, `--timeout none`, or `--idle-timeout 1h` to abort only if both Pi stdout and subzero worker/session logs go completely silent); timeouts kill the entire POSIX process group and force-remove the Docker container.
- **Unattended user-input handling (`--user-input auto|cancel|tty`, `--max-auto-continues N`):** Excludes `ask_user*` tools, auto-responds to Pi RPC `extension_ui_request` prompts (`select`/`confirm`/`input`/`editor`) with zero deadlocks, and symmetrically recovers from transient API errors or premature confirmation questions while recording `ui_requests_handled` and `auto_continues_used` in `result.json`.
- **Honest full token accounting:** Telemetry automatically sums the main Pi session **plus** all `.agents/subzero/sessions/*.jsonl` worker sessions (`input`, `cacheRead`, `output`, `totalTokens`, wall/active time, compactions, tool errors, and `egg-mind` state).

## Layout

```text
egg-bench/
├── profiles/                   # Agent arm configs (vanilla, eggmind, eggmind-spec, eggmind-spec-matched)
├── suites/                     # Multi-benchmark suite specs (regression, full-ab)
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
