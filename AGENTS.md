# splat-compute-worker

This repo does the GPU half of [Splats](https://github.com/benwilliams0540/Splats): solve, train and refine on a remote NVIDIA machine or Google Colab. The Mac half lives in Splats.

- **GPU work only.** Add nothing here that runs on the Mac: no local server, background process or helper. The Splats app runs no Python and writes no shell scripts; its `AGENTS.md` has that rule.
- **Single HTTP server in Rust.** The HTTP v1 server lives in Rust (`rust/`). Python (`src/splat_gpu_kernels/`) contains stateless CUDA/CPU compute kernels and the deterministic Colab `.pyz` payload only—do not reintroduce a Python HTTP server or Mac bridge daemon.
- **Replacing something:** if nothing uses the old path, delete it in the same PR. If something does, name it and link an issue saying what must happen first.
- `contract/` defines what the app and the worker say to each other. A change to it needs the matching change in Splats.
- Colab bills until a session is stopped. Never leave one running, and check with `colab sessions`.

## Checks

```bash
uv run --extra dev pytest -q
cargo test --manifest-path rust/Cargo.toml --locked
```
