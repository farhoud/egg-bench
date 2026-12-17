#!/usr/bin/env bash
# Isolated container entrypoint for egg-bench.
# IMPORTANT: All setup output MUST go to stderr (>&2) so stdout stays 100% pure for Pi RPC JSONL.
set -euo pipefail

export PATH="${HOME}/.local/bin:${HOME}/.pi/agent/bin:${PATH}"

# Allow git operations on bind-mounted workspaces regardless of host UID
git config --global --add safe.directory '*' >/dev/null 2>&1 || true

# Optional runtime fallback: if reggiellm-pi wasn't pre-installed during `docker build`,
# install it via the official qdash installer using QOHERENT_API_KEY from `.env`.
if [ ! -f /opt/reggiellm-pi/package.json ] \
   && [ -n "${QOHERENT_API_KEY:-}" ] \
   && [ "${EGG_BENCH_ALLOW_RUNTIME_REGGIELLM_INSTALL:-1}" = "1" ]; then
    install_url="${REGGIELLM_INSTALL_URL:-http://qdash/install.sh}"
    echo "[egg-bench] Installing reggiellm-pi from ${install_url} ..." >&2
    if curl -fsSL --max-time 15 "${install_url}" \
        | QOHERENT_API_KEY="${QOHERENT_API_KEY}" QOHERENT_USER="${QOHERENT_USER:-egg-bench}" sh >&2; then
        if [ -f "${HOME}/.pi/reggiellm-pi/package.json" ]; then
            mkdir -p /opt/reggiellm-pi
            cp -a "${HOME}/.pi/reggiellm-pi/." /opt/reggiellm-pi/
        fi
    else
        echo "[egg-bench] Warning: runtime reggiellm-pi install from ${install_url} failed." >&2
    fi
fi

# Bootstrap native Linux Python `.venv` inside the container (mounted separately from host `.venv`
# so macOS host venvs and Linux container venvs never collide).
if [ "${EGG_BENCH_BOOTSTRAP_VENV:-0}" = "1" ] && [ ! -x /workspace/.venv/bin/python ]; then
    py_ver="${EGG_BENCH_PYTHON_VERSION:-3.12}"
    echo "[egg-bench] Bootstrapping container Linux venv (python ${py_ver}) ..." >&2
    uv venv --python "${py_ver}" /workspace/.venv >&2
    if [ -n "${EGG_BENCH_DEPS:-}" ]; then
        # shellcheck disable=SC2086
        uv pip install --python /workspace/.venv/bin/python ${EGG_BENCH_DEPS} >&2
    fi
fi

exec "$@"
