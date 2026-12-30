# Splats Compute HTTP v1 Wire Contract

Single-source-of-truth schema and deterministic golden fixtures shared by:

- **Swift (`Splats`)**: `SplatHTTPComputeClient`
- **Rust (`splat-worker`)**: HTTP v1 server, durable job store, resumable uploads, SSE fan-out, and kernel IPC host
- **Python (`splat-gpu-kernels`)**: stateless CUDA/COLMAP/gsplat/refine kernels and deterministic Colab `.pyz` payload

## Files

- `protocol.schema.json`: JSON Schema Draft 2020-12 defining every HTTP v1 wire type and the local `KernelJobInput` / `KernelNDJSONEvent` IPC envelopes under `$defs`.
- `golden_fixtures/*.json`: deterministic test vectors for `swift test`, `cargo test`, and `pytest`.

## Versioning & Compatibility

- Wire protocol version is fixed at `protocolVersion: 1`.
- Additive optional fields may be added under v1 only if existing normalized legacy payloads remain byte-for-byte idempotent (for example, `reconstruct` and `train` normalized submissions omit `refineConfig` and unset multi-camera keys).
- Breaking changes (renaming/removing fields, tightening existing required invariants, or changing endpoint semantics) require bumping `protocolVersion` and creating a new schema version.
- Any wire change MUST update `protocol.schema.json`, add/update golden fixtures, and pass conformance tests across consumers before merging.

## Validation Layers

Consumers validate payloads in two layers:

1. **Structural (JSON Schema Draft 2020-12)**: types, enums, string patterns, bounds, required fields, and conditional rules (`stage == "refine"`, `mode == "fill_angles"`, `surfaceConstraints` requiring `metersPerSourceUnit`, `matcher == "pairs"` requiring `matchPairsPath`).
2. **Semantic & Runtime (beyond JSON Schema)**:
   - Unique `(role, relativePath)` keys across `files`.
   - When `stage == "reconstruct"` and `matchPairsPath` is set, `matchPairsPath` must match a declared file with role `"reconstruction"` or `"capture"`.
   - `surfaceConstraints[*].rotationXYZW`: normalized unit quaternion (`|‖q‖ - 1| <= 1e-3`).
   - `targetCameras[*].id`: unique across `targetCameras`.
   - `targetCameras[*].worldToCamera`: row-major 4×4 rigid OpenCV pose with bottom row `[0, 0, 0, 1]` (`tol 1e-5`), orthonormal upper-left 3×3 rotation `R` (`|R^T R - I| <= 1e-3`), and proper handedness `det(R) = +1` (`tol 1e-3`).
   - `refineConfig.model`: must be advertised by the worker (`GET /v1/health` `capabilities.refine`), support `refineConfig.mode`, and have its `requiresReferenceFrames` (`role == "capture"`) and `requiresReconstruction` (`role == "reconstruction"`) satisfied by `files`.
   - Normalized legacy `reconstruct`/`train` submissions normalize `cameraModel` / `cameraModelsByGroup` values to uppercase with underscores (`simple-radial` -> `SIMPLE_RADIAL`) and sort `cameraModelsByGroup` keys.

## Local Kernel IPC (`KernelJobInput` / `KernelNDJSONEvent`)

- Rust `splat-worker` validates HTTP v1 submissions and passes a `KernelJobInput` JSON document to `splat-gpu-kernels` with resolved `inputDir`, `outputDir`, and normalized `submission`.
- Python `splat-gpu-kernels` emits one `KernelNDJSONEvent` JSON object per line.
- For artifacts, kernels emit `kernelArtifact` (relative path under `outputDir`); the host hashes (`sha256`), sizes (`byteCount`), registers an `ArtifactMetadata` record, assigns a monotonic `sequence`, and emits a standard HTTP v1 `JobEvent` over SSE.
- Stateless Colab `.pyz` kernels emit `remoteArtifact` (`remotePath`) using the same schema.

### Google Drive drop-box (`driveDropbox`, Colab payload only)

The payload reads `driveDropbox` from `submission.json` (or `kernel-job-input.json` beside it). `splat-worker` rejects it over HTTP, because it names an absolute path to write and can shut the machine down.

- Every `checkpointIntervalSteps`: `checkpoint_latest.ply`, then `checkpoint_latest.json` (its `sha256` tells you whether the two match).
- After success: each final artifact, then `manifest.json`, then `DRIVE_DONE`. Read nothing until `DRIVE_DONE` exists. Files are replaced atomically.
- Then `DONE` is written to the output directory. If `selfUnassignGraceSeconds > 0`, the payload waits that long for the client to create `CLIENT_ACK` there. With no ack it flushes Drive and unassigns the VM.
- The VM is left running if the job fails, the Drive sync or flush fails, or the folder is not on a mounted volume, because the VM may then hold the only copy.
- Drive errors are `warning` events and never fail the job.

## Consumer Conformance Checks

- **Python (`pytest`)**: `uv run --extra dev pytest tests/test_contract_conformance.py`
  - Validates every valid golden fixture against its `$defs` entry in `contract/protocol.schema.json`.
  - Verifies structural rejection against `contract/protocol.schema.json` and error-code integrity for `golden_fixtures/invalid_submissions.json`.
- **Rust (`cargo test`)**: deserialize each `valid_*.json` fixture into `serde` wire structs, validate against `contract/protocol.schema.json`, and assert every entry in `invalid_submissions.json` is rejected with `expectedErrorCode`.
- **Swift (`swift test`)**: decode each `valid_*.json` fixture with `JSONDecoder`, round-trip encode/decode `JobSubmission` / `JobEvent` / `HealthResponse` / `StatusResponse`, and assert client-side preflight rejects `invalid_submissions.json` vectors.

## Golden Fixture Index

| Fixture | Schema `$defs` Target | Purpose |
| --- | --- | --- |
| `valid_health.json` | `HealthResponse` | Linux CUDA worker health + `difix_ref` descriptor |
| `valid_status_colab.json` | `StatusResponse` | Authenticated `colab-bridge` status with `ColabStatus` |
| `valid_reconstruct_single_camera.json` | `JobSubmission` | Legacy single-camera GLOMAP reconstruction |
| `valid_reconstruct_multicam_pairs.json` | `JobSubmission` | Multi-camera `per_folder` + custom `pairs` matching |
| `valid_train_gsplat.json` | `JobSubmission` | `gsplat` training with `scenePrep` |
| `valid_refine_water_reflective.json` | `JobSubmission` | `water_reflective` refine with finite OBB + scale |
| `valid_refine_fill_angles.json` | `JobSubmission` | `fill_angles` refine with 3 rigid OpenCV target pins |
| `valid_job_created.json` | `JobCreatedResponse` | `POST /v1/jobs` creation response |
| `valid_job_status.json` | `JobStatusResponse` | `GET /v1/jobs/{jobId}` full job status + artifacts |
| `valid_events_stream.json` | `JobEvent[]` | Ordered SSE event sequence across all core event kinds |
| `valid_error_responses.json` | `ErrorResponse[]` | Canonical HTTP v1 error payloads |
| `valid_kernel_job_input.json` | `KernelJobInput` | Rust -> Python local kernel IPC job input |
| `valid_kernel_ndjson_events.json` | `KernelNDJSONEvent[]` | Python -> Rust local kernel NDJSON stream |
| `invalid_submissions.json` | Negative vectors | `{ name, payload, expectedErrorCode }` rejection matrix |
