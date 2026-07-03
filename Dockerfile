# syntax=docker/dockerfile:1.6

# Base image selector:
#   - amd64: public python:3.11-slim.
#   - arm64-apple: public python:3.11-slim for Apple Container / Mac CPU runs.
#   - arm64-dgx: NGC PyTorch for DGX Spark / GB10 CUDA runs.
#
# Use BASE_FLAVOR=arm64-dgx only on machines that can authenticate to NGC.
ARG TARGETARCH=amd64
ARG BASE_FLAVOR=amd64
FROM python:3.11-slim AS base-amd64
FROM python:3.11-slim AS base-arm64-apple
FROM nvcr.io/nvidia/pytorch:25.11-py3 AS base-arm64-dgx

FROM base-${BASE_FLAVOR} AS runtime

ARG TARGETARCH
ARG BASE_FLAVOR

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

# System dependencies. NGC already ships much of the compiler stack; public
# Python bases need it installed explicitly.
RUN apt-get update && \
    if [ "$BASE_FLAVOR" = "arm64-dgx" ]; then \
        apt-get install -y --no-install-recommends \
            curl \
            libpq-dev \
            libboost-all-dev \
            libcairo2-dev \
            libeigen3-dev && \
        curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
        apt-get install -y --no-install-recommends nodejs; \
    else \
        apt-get install -y \
            build-essential \
            git \
            curl \
            libpq-dev \
            libboost-all-dev \
            libcairo2-dev \
            libeigen3-dev && \
        curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
        apt-get install -y nodejs; \
    fi && \
    rm -rf /var/lib/apt/lists/*

# On arm64-dgx (NGC base), PyTorch links against UCC at /opt/hpcx/ucc/lib,
# which in turn depends on UCX symbols (libucs) in /opt/hpcx/ucx/lib.
# A stale system libucs.so.0 exists in /lib/aarch64-linux-gnu (registered by
# aarch64-linux-gnu.conf which is processed earlier than "hpcx.conf" in
# lexical order), so ldconfig picks the old one first and `import torch`
# fails with "undefined symbol: ucs_config_doc_nop". We prepend HPC-X by
# using a "000-" prefix so it wins the cache ordering race, without leaking
# paths into amd64 builds.
RUN if [ "$BASE_FLAVOR" = "arm64-dgx" ]; then \
        printf '%s\n' \
            '/opt/hpcx/ucx/lib' \
            '/opt/hpcx/ucc/lib' \
            > /etc/ld.so.conf.d/000-hpcx.conf && \
        ldconfig; \
    fi

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Dependency metadata (for Docker layer caching)
COPY pyproject.toml uv.lock README.md ./

# On arm64-dgx, pre-create the project venv with --system-site-packages so the
# CUDA-enabled torch/torchvision/torchaudio that NGC ships in the system
# Python are importable from inside the venv. uv sync will then reuse this
# existing venv (see UV_PROJECT_ENVIRONMENT) and install the rest of our
# dependencies on top of it. On amd64 we let uv create the venv implicitly.
RUN if [ "$BASE_FLAVOR" = "arm64-dgx" ]; then \
        uv venv --system-site-packages /app/.venv; \
    fi

# Install third-party dependencies only (not the local project) so this
# expensive layer is cached independently of source-code changes.
# - arm64-dgx: skip torch/torchvision/torchaudio (reuse NGC's CUDA PyTorch) and
#   the SynPlanner family (no aarch64 wheels). SynPlanner is lazy-imported
#   so it is never imported unless a retrosynthesis tool is invoked.
# - amd64 and arm64-apple: install from PyPI.
RUN if [ "$BASE_FLAVOR" = "arm64-dgx" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra prediction --extra hic --extra desc1d \
            --no-install-package torch \
            --no-install-package torchvision \
            --no-install-package torchaudio \
            --no-install-package synplanner \
            --no-install-package cgrtools-stable \
            --no-install-package chython-synplan \
            --no-install-package chytorch-synplan \
            --no-install-package chytorch-rxnmap-synplan; \
    else \
        uv sync --frozen --no-dev --no-install-project --extra prediction --extra hic --extra desc1d; \
    fi

# Application source
COPY . .

# Install the local cs_copilot package into the already-populated venv
RUN if [ "$BASE_FLAVOR" = "arm64-dgx" ]; then \
        uv sync --frozen --no-dev --extra prediction --extra hic --extra desc1d \
            --no-install-package torch \
            --no-install-package torchvision \
            --no-install-package torchaudio \
            --no-install-package synplanner \
            --no-install-package cgrtools-stable \
            --no-install-package chython-synplan \
            --no-install-package chytorch-synplan \
            --no-install-package chytorch-rxnmap-synplan; \
    else \
        uv sync --frozen --no-dev --extra prediction --extra hic --extra desc1d; \
    fi

# Prisma / Node dependencies
COPY package.json ./
COPY prisma ./prisma

RUN npm install \
    && if [ -f prisma/schema.prisma ]; then \
        npx prisma generate --schema=prisma/schema.prisma; \
    else \
        echo "Prisma schema not found; skipping prisma generate."; \
    fi

# Runtime prep
RUN mkdir -p /app/data

# Copy and configure entrypoint script
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["uv", "run", "--no-sync", "chainlit", "run", "chainlit_app.py", "--host", "0.0.0.0", "--port", "8000"]
