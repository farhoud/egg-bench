# Multi-stage isolated benchmark runtime for egg-bench:
#   Stage 1: Compile static musl Linux `egg_mind` binary (runs on Ubuntu/Debian/Alpine TB images)
#   Stage 2: Node 22 + Python 3.12 + uv + self-contained Pi (/opt/egg-bench-pi) + reggiellm-pi + egg-mind + subzero
# Zero host ~/.pi/agent files and zero API keys are ever baked into this image.

FROM rust:slim-bookworm AS egg-mind-builder

RUN apt-get update && apt-get install -y --no-install-recommends musl-tools && rm -rf /var/lib/apt/lists/*
WORKDIR /build/egg-mind
COPY egg-mind/Cargo.toml egg-mind/Cargo.lock ./
COPY egg-mind/src ./src
COPY egg-mind/kernel ./kernel
RUN set -eu; \
    TARGET="$(uname -m)-unknown-linux-musl"; \
    rustup target add "${TARGET}"; \
    cargo build --release --locked --target "${TARGET}" 2>/dev/null \
        || cargo build --release --target "${TARGET}"; \
    cp "target/${TARGET}/release/egg_mind" /build/egg_mind


FROM ghcr.io/astral-sh/uv:0.6.14 AS uv-bin


FROM node:22-bookworm-slim AS runtime

ARG PI_NPM_PACKAGE=@earendil-works/pi-coding-agent@1.5.2
ARG REGGIELLM_BASE=http://qdash
ARG REGGIELLM_FALLBACK_BASE=http://mahdash
ARG INSTALL_REGGIELLM=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        build-essential \
        ca-certificates \
        curl \
        git \
        jq \
        procps \
        python3 \
        python3-dev \
        python3-venv \
        ripgrep \
        tar \
    && rm -rf /var/lib/apt/lists/*

# Fast Python environment manager (uv) for Commit0 & MLE-bench workspaces
COPY --from=uv-bin /uv /uvx /usr/local/bin/

# Install isolated Pi CLI into self-contained `/opt/egg-bench-pi` so layering onto
# Terminal-Bench task images never overwrites the task's own Node.js or npm packages.
RUN mkdir -p /opt/egg-bench-pi/bin && \
    cp /usr/local/bin/node /opt/egg-bench-pi/bin/node && \
    npm install --prefix /opt/egg-bench-pi "${PI_NPM_PACKAGE}" && \
    npm cache clean --force && \
    printf '#!/bin/sh\nexport NODE_PATH="/opt/egg-bench-pi/node_modules${NODE_PATH:+:$NODE_PATH}"\nexec /opt/egg-bench-pi/bin/node /opt/egg-bench-pi/node_modules/.bin/pi "$@"\n' \
        > /opt/egg-bench-pi/bin/pi && \
    chmod 755 /opt/egg-bench-pi/bin/pi && \
    ln -sf /opt/egg-bench-pi/bin/pi /usr/local/bin/pi

# Install compiled static Linux egg_mind binary inside /opt/egg-mind/bin (symlinked into /usr/local/bin)
# so masking /opt/egg-mind with an empty tmpfs in vanilla containers cleanly hides both the binary and extension.
COPY --from=egg-mind-builder /build/egg_mind /opt/egg-mind/bin/egg_mind
RUN chmod 755 /opt/egg-mind/bin/egg_mind && \
    ln -sf /opt/egg-mind/bin/egg_mind /usr/local/bin/egg_mind

COPY egg-mind/extensions/pi /opt/egg-mind/extensions/pi
COPY egg-mind/skills /opt/egg-mind/skills

# Install Subzero Pi extension package
COPY subzero/dist-pi-package /opt/subzero/dist-pi-package

# Install reggiellm-pi provider package (either staged at build time or fetched from qdash release.json;
# zero credentials are required or stored in the image)
COPY reggiellm-pi /opt/reggiellm-pi
RUN set -eu; \
    if [ "${INSTALL_REGGIELLM}" = "1" ] && [ ! -f /opt/reggiellm-pi/package.json ]; then \
        mkdir -p /opt/reggiellm-pi; \
        fetched=0; \
        for base in "${REGGIELLM_BASE}" "${REGGIELLM_FALLBACK_BASE}"; do \
            if curl -fsSL --max-time 5 "${base}/release.json" -o /tmp/reggiellm-release.json; then \
                tarball="$(node -e 'const fs=require("fs"); const d=JSON.parse(fs.readFileSync("/tmp/reggiellm-release.json","utf8")); const p=typeof d.payload==="string"?JSON.parse(Buffer.from(d.payload,"base64").toString("utf8")):(d.payload||d); process.stdout.write(p.tarball||"");')"; \
                if [ -n "${tarball}" ] && curl -fsSL --max-time 30 "${base}/${tarball}" -o /tmp/reggiellm.tgz; then \
                    tar -xzmf /tmp/reggiellm.tgz -C /opt/reggiellm-pi; \
                    rm -f /tmp/reggiellm.tgz /tmp/reggiellm-release.json; \
                    fetched=1; \
                    break; \
                fi; \
            fi; \
        done; \
        rm -f /tmp/reggiellm.tgz /tmp/reggiellm-release.json; \
        if [ "${fetched}" = "0" ]; then \
            echo "[egg-bench] Note: reggiellm-pi not fetched during build (offline/off-VPN); entrypoint can install via qdash/install.sh at runtime." >&2; \
        fi; \
    fi

# Register `egg-mind` named extension globally inside the container for subzero workers
# (both `/root/.agents/subzero.yaml` for root/TB runs and world-readable `/etc/egg-bench/subzero-global.yaml`
# for Linux non-root `--user UID:GID` runs)
RUN mkdir -p /root/.agents /etc/egg-bench /pi-agent /sessions /workspace /cache/uv && \
    { \
      printf 'hosts:\n  pi:\n'; \
      if [ -f /opt/reggiellm-pi/index.ts ]; then \
        printf '    extensions:\n      - /opt/reggiellm-pi/index.ts\n'; \
      fi; \
      printf '    named_extensions:\n      egg-mind: /opt/egg-mind/extensions/pi/index.mjs\n'; \
    } > /etc/egg-bench/subzero-global.yaml && \
    cp /etc/egg-bench/subzero-global.yaml /root/.agents/subzero.yaml && \
    chmod -R a+rX /opt/egg-bench-pi /opt/egg-mind /opt/subzero /opt/reggiellm-pi /etc/egg-bench && \
    chmod 1777 /cache/uv && \
    if [ ! -f /opt/reggiellm-pi/package.json ]; then chmod 1777 /opt/reggiellm-pi; fi

COPY entrypoint.sh /opt/egg-bench/entrypoint.sh
RUN chmod 755 /opt/egg-bench/entrypoint.sh

ENV PI_CODING_AGENT_DIR=/pi-agent \
    REGGIELLM_PI_NO_OUTAGE_PROMPT=1 \
    REGGIELLM_PI_NO_UPDATE_CHECK=1 \
    PI_TELEMETRY=0 \
    UV_CACHE_DIR=/cache/uv \
    PATH="/root/.local/bin:/root/.pi/agent/bin:${PATH}"

WORKDIR /workspace
ENTRYPOINT ["/opt/egg-bench/entrypoint.sh"]
