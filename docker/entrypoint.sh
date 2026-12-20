#!/usr/bin/env bash
# Isolated container entrypoint for egg-bench (macOS Docker Desktop & native Linux).
# IMPORTANT: All setup output MUST go to stderr (>&2) so stdout stays 100% pure for Pi RPC JSONL.
set -euo pipefail

# Ensure a writable HOME directory even when invoked on Linux with arbitrary `--user UID:GID`
if [ -z "${HOME:-}" ] || [ "${HOME}" = "/" ] || [ ! -w "${HOME}" ]; then
    export HOME="/tmp/bench-home"
fi
mkdir -p "${HOME}/.agents" "${HOME}/.cache"

export PATH="${HOME}/.local/bin:${HOME}/.pi/agent/bin:${PATH}"

if [ "${EGG_BENCH_ISOLATE_VANILLA:-0}" = "1" ]; then
    unset EGG_MIND_DIR EGG_MIND_BIN SUBZERO_EXT || true
    rm -f "${HOME}/.agents/subzero.yaml" /root/.agents/subzero.yaml 2>/dev/null || true
else
    # Ensure subzero global named_extensions (`egg-mind`) is available under the active $HOME
    if [ ! -f "${HOME}/.agents/subzero.yaml" ] && [ -f /etc/egg-bench/subzero-global.yaml ]; then
        cp /etc/egg-bench/subzero-global.yaml "${HOME}/.agents/subzero.yaml"
    fi
fi

# Ensure UV_CACHE_DIR is writable (handles Linux non-root UIDs against root-owned named volumes)
if [ -z "${UV_CACHE_DIR:-}" ] || [ ! -w "${UV_CACHE_DIR}" ]; then
    export UV_CACHE_DIR="${HOME}/.cache/uv"
    mkdir -p "${UV_CACHE_DIR}"
fi

# Allow git operations on bind-mounted workspaces regardless of host UID
git config --global --add safe.directory '*' >/dev/null 2>&1 || true
git config --global user.name "${GIT_AUTHOR_NAME:-egg-bench}" >/dev/null 2>&1 || true
git config --global user.email "${GIT_AUTHOR_EMAIL:-egg-bench@local}" >/dev/null 2>&1 || true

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

# Ensure subzero children spawned with `-ne` also load reggiellm-pi when installed
if [ "${EGG_BENCH_ISOLATE_VANILLA:-0}" != "1" ] \
   && [ -f /opt/reggiellm-pi/index.ts ] && [ -f "${HOME}/.agents/subzero.yaml" ] \
   && ! grep -q '/opt/reggiellm-pi/index.ts' "${HOME}/.agents/subzero.yaml"; then
    cat > "${HOME}/.agents/subzero.yaml" <<'EOF'
hosts:
  pi:
    extensions:
      - /opt/reggiellm-pi/index.ts
    named_extensions:
      egg-mind: /opt/egg-mind/extensions/pi/index.mjs
EOF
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
