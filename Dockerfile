# syntax=docker/dockerfile:1

# -----------------------------------------------------------------------------
# Stage 1: Build native Rust `splat-worker` binary with dynamic NVML telemetry
# -----------------------------------------------------------------------------
FROM rust:1.94-bookworm AS rust-builder

WORKDIR /build

COPY rust/Cargo.toml rust/Cargo.lock ./rust/
COPY rust/crates ./rust/crates

RUN cargo build --release --locked \
    --manifest-path rust/Cargo.toml \
    --bin splat-worker \
    --features splat-worker/nvml \
    && strip /build/rust/target/release/splat-worker

# -----------------------------------------------------------------------------
# Stage 2: CUDA runtime + uv-locked `splat-gpu-kernels` + Rust `splat-worker` PID 1
#
# Keep the `devel` CUDA image (rather than `runtime`) so `nvcc`, CUDA headers,
# and `g++` stay available if `gsplat` falls back to JIT compilation on a GPU SM
# architecture or PyTorch/CUDA combination without a matching prebuilt AOT wheel
# in `wheels/manifest.json`.
# -----------------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_PYTHON=python3.11 \
    UV_PYTHON_PREFERENCE=only-system \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3.11-dev \
    g++ git ca-certificates curl \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Copy `uv` binary for reproducible lockfile-pinned CUDA environment installs.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/

RUN useradd --uid 10001 --create-home --shell /bin/bash worker && \
    mkdir -p /app /opt/venv /workspace/splats-worker && \
    chown -R worker:worker /app /opt/venv /workspace/splats-worker

WORKDIR /app

# Install uv-locked CUDA dependencies (PyTorch CUDA, pycolmap-cuda12, gsplat,
# pytorch-msssim, numpy, pillow) first to maximize Docker layer caching.
COPY --chown=worker:worker pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra cuda --no-install-project

# Install `splat-gpu-kernels` into `/opt/venv` (non-editable for immutable runtime).
COPY --chown=worker:worker src ./src
COPY --chown=worker:worker wheels ./wheels
RUN uv sync --frozen --no-dev --extra cuda --no-editable && \
    chown -R worker:worker /opt/venv

# Copy the compiled Rust `splat-worker` daemon from Stage 1.
COPY --from=rust-builder --chmod=0755 /build/rust/target/release/splat-worker /usr/local/bin/splat-worker

USER worker

EXPOSE 8765
VOLUME ["/workspace/splats-worker"]

# Rust `splat-worker` runs as PID 1 and supervises `splat-gpu-kernels` child process groups.
ENTRYPOINT ["splat-worker", "serve"]
CMD ["--host", "0.0.0.0", "--port", "8765", "--data-dir", "/workspace/splats-worker", "--runner", "cuda"]
