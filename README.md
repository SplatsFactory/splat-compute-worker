# splat-compute-worker

Cross-platform remote GPU worker daemon, wire contract, and modular CUDA compute kernels implementing **Splats Compute HTTP v1** for [Splats Factory](https://github.com/benwilliams0540/Splats).

> [!WARNING]
> **Deprecation notice (`splats-colab-bridge`):** The legacy local Python `splats-colab-bridge` daemon (`src/splat_compute_worker/colab_bridge.py`) is **deprecated** for macOS users and superseded by native direct Google Colab execution inside **Splats Factory** (which uploads and runs `splat-colab-payload.pyz` directly without a local bridge daemon). The bridge remains temporarily available during final live L4 E2E validation and will be removed in a follow-up release.

## 3-Layer Architecture

One versioned contract fronts every local and remote NVIDIA GPU runtime:

```text
Splats Factory (Swift SplatHTTPComputeClient)
   ├──▶ Direct Google Colab (macOS) ──▶ splat-colab-payload.pyz (splat_gpu_kernels + wheels/manifest.json)
   └──▶ HTTPS /v1/* ──▶ Rust splat-worker / splat-worker.exe (Linux & Windows NVIDIA PCs, Docker/OCI)
                           ├──▶ --runner cuda       ──▶ splat-gpu-kernels (reconstruct / train / refine)
                           └──▶ --runner native-cli ──▶ colmap / glomap / brush (zero Python)
```

| Layer | Location | Responsibility |
| --- | --- | --- |
| **1. Single Wire & IPC Contract** | [contract/protocol.schema.json](contract/protocol.schema.json) & [contract/golden_fixtures/](contract/golden_fixtures/) | JSON Schema Draft 2020-12 + deterministic golden fixtures shared by Swift (`Splats`), Rust (`splat-worker`), and Python (`splat_gpu_kernels`). Covers HTTP v1 endpoints and local `KernelJobInput` / `KernelNDJSONEvent` IPC. See [contract/README.md](contract/README.md). |
| **2. Native Rust Daemon** | [rust/](rust/) (`splat-compute-core`, `splat-worker`) | Cross-platform Linux & Windows (`splat-worker.exe`) HTTP v1 daemon (`serve`, `doctor`, `gc`) with HTTP/1.1 + HTTP/2, optional built-in `rustls` TLS (`--tls-cert`/`--tls-key`), durable resumable uploads & capture caching, monotonic SSE (`?after={seq}`), `Range` artifact streaming, dynamic NVML + `nvidia-smi` telemetry, and OS process-tree VRAM supervision (Unix process groups / Win32 Job Objects). |
| **3. Modular Python GPU Kernels** | [src/splat_gpu_kernels/](src/splat_gpu_kernels/) & [wheels/manifest.json](wheels/manifest.json) | Stateless CUDA stage kernels: `reconstruct/` (`pycolmap-cuda12` multi-cam/GLOMAP/pairs), `train/` (`gsplat` MCMC + SH0 preview splats & camera renders), and `refine/enhancers/` (`difix_ref`, `genfusion` 24 GB-safe sequential refine). Runs under `splat-worker --runner cuda` or packaged into a deterministic `splat-colab-payload.pyz` zipapp using SHA-256-verified prebuilt AOT CUDA wheels from `wheels/manifest.json`. |

---

## Quick Start

### 1. Linux NVIDIA GPU via Docker / OCI (RunPod, Modal, Vast, home server)

The multi-stage [Dockerfile](Dockerfile) compiles Rust `splat-worker` (with `--features nvml`) as PID 1 and layers it onto a `uv`-locked CUDA `splat-gpu-kernels` environment running as non-root user `worker`:

```bash
docker build -t splat-worker:cuda .

docker run --rm --gpus all \
  -p 8765:8765 \
  -e SPLAT_WORKER_TOKEN="$(openssl rand -base64 32)" \
  -v splats-worker-data:/workspace/splats-worker \
  splat-worker:cuda
```

Always front non-loopback workers with HTTPS/TLS (`--tls-cert` / `--tls-key`, Tailscale HTTPS, or a reverse proxy) and a strong random `SPLAT_WORKER_TOKEN`.

### 2. Native Rust `splat-worker` (Linux & Windows NVIDIA Hosts)

Prebuilt `splat-worker-linux-x86_64.tar.gz` and `splat-worker-windows-x86_64.zip` binaries (built with `--features nvml` and Win32 Job Objects on Windows) are published on [GitHub Releases](https://github.com/SplatsFactory/splat-compute-worker/releases) alongside `SHA256SUMS.txt`.

- **Windows NVIDIA PC (PowerShell / NSSM / Task Scheduler / Tailscale HTTPS):** follow the dedicated [Windows Headless GPU Setup Guide](docs/windows-headless-gpu.md).
- **Linux host (from source or release binary):**

```bash
# Optional: build from source with NVML telemetry
cargo build --release --locked --manifest-path rust/Cargo.toml --bin splat-worker --features splat-worker/nvml

# Install uv-locked Python CUDA kernels into a local venv
uv sync --frozen --no-dev --extra cuda

# Check GPU, kernel binaries, storage, and lockfile
splat-worker doctor --no-endpoint-check

# Serve over HTTPS or loopback (e.g. behind Tailscale Serve)
export SPLAT_WORKER_TOKEN="$(openssl rand -base64 32)"
splat-worker serve \
  --host 127.0.0.1 \
  --port 8765 \
  --data-dir /workspace/splats-worker \
  --runner cuda
```

`splat-worker` subcommands:
- `splat-worker serve` — runs the HTTP v1 server (`--runner cuda`, `--runner native-cli`, or `--runner mock`; supports `--tls-cert` / `--tls-key`, `--kernel-cmd`, `--enable-refine-model`).
- `splat-worker doctor [--json]` — checks NVIDIA GPU (NVML / `nvidia-smi`), kernel & native CLI binaries (`colmap`, `glomap`, `brush`), disk usage, lockfile, and `/v1/health`.
- `splat-worker gc [--max-gb 4.0] [--max-age-days 7] [--dry-run] [--json]` — purges old or over-budget terminal jobs and capture-cache files while protecting active jobs.

### 3. Colab Payload (`.pyz`) & Prebuilt AOT Wheel Manifest

Build the deterministic, self-contained Colab zipapp bundling only `splat_gpu_kernels` and [wheels/manifest.json](wheels/manifest.json) (zero server/bridge code):

```bash
python3 scripts/build_colab_payload.py --out dist/splat-colab-payload.pyz
(cd dist && sha256sum -c splat-colab-payload.pyz.sha256)
```

Release tags (`v*`) automatically publish `splat-colab-payload.pyz` and `splat-colab-payload.pyz.sha256` alongside the Linux and Windows `splat-worker` archives.

### 4. Local Mock Worker (UI & Protocol Testing Without a GPU)

```bash
cargo run --manifest-path rust/Cargo.toml --bin splat-worker -- \
  serve --runner mock --host 127.0.0.1 --port 8765 --token dev-token
```

(`--no-auth` is permitted only with `--runner mock` on loopback.)

---

## Deprecated: Legacy `splats-colab-bridge`

> [!CAUTION]
> **Deprecated:** New macOS setups should use **direct Google Colab inside Splats Factory** instead of installing `splats-colab-bridge`. The commands below are retained only for existing users until live L4 E2E migration completes.

<details>
<summary>Legacy <code>splats-colab-bridge</code> reference (Python 3.12+)</summary>

```bash
uv tool install --python 3.13 --with-executables-from google-colab-cli \
  "splat-compute-worker[colab] @ git+https://github.com/SplatsFactory/splat-compute-worker.git"

splats-colab-bridge doctor
splats-colab-bridge
splats-colab-bridge token
```

- Enforces loopback-only binding (`127.0.0.1`, `localhost`, `::1`) and a `0600` bearer token at `~/.config/splats-colab-bridge/token`.
- Tracks owned sessions in `owned_sessions.json` and calls `colab stop -s <session>` on job finish, failure, cancel, and clean exit (cannot stop sessions if your Mac sleeps, loses power, or is `SIGKILL`ed—always check `colab sessions` after an unexpected interruption).

</details>

---

## Development & Verification

```bash
# Python contract, kernel & legacy bridge tests
uv run --extra dev pytest -q

# Rust workspace tests, Clippy & Windows cross-check
cargo test --manifest-path rust/Cargo.toml --locked
cargo clippy --manifest-path rust/Cargo.toml --locked --all-targets -- -D warnings
cargo check --manifest-path rust/Cargo.toml --locked --target x86_64-pc-windows-gnu --features splat-worker/nvml

# Build & verify Colab .pyz zipapp
python3 scripts/build_colab_payload.py --out dist/splat-colab-payload.pyz
(cd dist && sha256sum -c splat-colab-payload.pyz.sha256)
```

## Documentation

- [contract/README.md](contract/README.md) — Wire schema, IPC contract, and golden fixture conformance guide
- [docs/http-v1-spec.md](docs/http-v1-spec.md) — Splats Compute HTTP v1 protocol specification
- [docs/windows-headless-gpu.md](docs/windows-headless-gpu.md) — Native Windows headless NVIDIA GPU setup & Win32 Job Object safety
- [SECURITY.md](SECURITY.md) — Trust boundaries, auth enforcement, and vulnerability reporting
