"""Stateless CLI and stage executors (`reconstruct`, `train`, `refine`) for `splat-gpu-kernels`.

Designed to be spawned directly by Rust `splat-worker` or Google Colab (`colab_bootstrap.py`).
Reads `<job-dir>/submission.json`, resolves inputs strictly under `<job-dir>` (or `<job-dir>/inputs`
when present), writes artifacts to `<output-dir>`, and emits redacted NDJSON events.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import sqlite3
import sys
import tarfile
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

from .dropbox import (
    CLIENT_CLAIM_NAME,
    COPY_CHUNK_BYTES,
    DRIVE_DONE_NAME,
    FAILURE_NAME,
    HANDOFF_CLAIM_NAME,
    LEGACY_CLIENT_ACK_NAME,
    CheckpointSync,
    DriveDropbox,
    UnassignOnce,
    atomic_write_json,
    emit_dropbox_warning,
    open_regular_file,
    parse_dropbox,
    release_vm_at_wall_limit,
    sync_failure_report,
    sync_final_artifacts,
    wait_for_client_claim_or_unassign,
)
from .events import EventWriter, query_nvidia_gpu, redact_secrets, utc_now_iso
from .reconstruct import (
    camera_intrinsics,
    cluster_stats,
    clusters_to_keep,
    compute_camera_group_stats,
    extract_features_grouped,
    list_capture_images,
    locate_sparse_model,
    require_solver,
    resolve_match_pairs_file,
    run_custom_pairs_matching,
    run_mapping,
    run_two_stage_exhaustive_matching,
    safe_image_path,
    undistort_colmap_to_pinhole,
)
from .refine import (
    build_brush_cameras,
    build_fill_angles_trajectories,
    build_repair_candidate_cameras,
    cameras_seeing_region,
    clear_cuda_cache,
    cuda_eval_holdout,
    cuda_phase_a_render,
    cuda_phase_b_enhance,
    cuda_phase_c_distill,
    cuda_train_repair_layer,
    execute_sequential_refine_rounds,
    get_cuda_vram_stats,
    load_ply_to_gsplat_params,
    merge_layer,
    reconcile_matched_holdout_eval,
    reset_cuda_peak_memory_stats,
    run_with_oom_resolution_backoff,
    save_gsplat_params_to_ply,
    split_holdout_indices,
)
from .train import run_gsplat_training, write_sparse_points_as_splat_ply
from .wheels import ensure_packages

CANCEL_NAME = "CANCEL"
EXIT_STATUS_NAME = "EXIT_STATUS"
# A stopped job gets this long to save its work before the VM is released regardless.
WALL_LIMIT_BACKSTOP_SECONDS = 15 * 60
WALL_LIMIT_DETAIL = "Stopped at the 12-hour Google Colab safety limit."


class JobStopped(Exception):
    """The job ended early because of `CANCEL` or the wall-clock limit."""


def _raise_if_stopped(cancel_ev: threading.Event | None) -> None:
    if cancel_ev is not None and cancel_ev.is_set():
        raise JobStopped


def ensure_cuda_arch_env() -> None:
    """Populate TORCH_CUDA_ARCH_LIST from the active GPU capability when unset."""
    import torch

    if torch.cuda.is_available() and "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def resolve_inputs_root(job_dir: Path) -> Path:
    """Return `<job-dir>/inputs` if that layout exists, otherwise `<job-dir>` directly."""
    candidate = job_dir / "inputs"
    if candidate.is_dir():
        return candidate
    return job_dir


def _default_write_sparse_snapshot(path: Path, pts: Any, max_points: int = 120_000) -> None:
    rows = [
        (float(r[0]), float(r[1]), float(r[2]), int(r[3]), int(r[4]), int(r[5]))
        for r in pts
    ]
    write_sparse_points_as_splat_ply(path, rows, max_points=max_points)


MATCHING_HEARTBEAT_INTERVAL_SECONDS = 25.0


def _read_colmap_match_count(db_path: Path) -> int | None:
    """Read-only snapshot of COLMAP `database.db` `matches` row count, or None if unavailable."""
    if not db_path.is_file():
        return None
    conn: sqlite3.Connection | None = None
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=0.5)
        row = conn.execute("SELECT COUNT(*) FROM matches").fetchone()
        return int(row[0]) if row is not None and row[0] is not None else None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def start_matching_heartbeat(
    *,
    db_path: Path,
    solver: str,
    matcher: str,
    total_images: int,
    emit_fn: Callable[[dict[str, Any]], Any],
    query_gpu_fn: Callable[[], dict[str, Any]] = query_nvidia_gpu,
    interval_seconds: float = MATCHING_HEARTBEAT_INTERVAL_SECONDS,
) -> tuple[threading.Event, threading.Thread]:
    """Start a daemon thread emitting periodic COLMAP matching progress events until stopped."""
    stop_ev = threading.Event()
    t_start = time.monotonic()

    def _loop() -> None:
        while not stop_ev.wait(timeout=interval_seconds):
            elapsed = time.monotonic() - t_start
            match_count = _read_colmap_match_count(db_path)
            if match_count is not None:
                detail = (
                    f"Running {matcher} GPU matching ({match_count} matched pairs, {elapsed:.0f}s elapsed)"
                )
            else:
                detail = f"Running {matcher} GPU matching ({elapsed:.0f}s elapsed)"
            try:
                gpu_info = query_gpu_fn()
            except Exception:
                gpu_info = {}
            try:
                emit_fn(
                    {
                        "kind": "progress",
                        "phase": "reconstructing",
                        "subphase": f"match:{matcher}",
                        "detail": detail,
                        "current": 1,
                        "total": 3,
                        "reconstruction": {
                            "solver": solver,
                            "stageName": "matching",
                            "registeredImages": 0,
                            "totalImages": total_images,
                        },
                        "gpu": gpu_info,
                    }
                )
            except Exception:
                pass

    thread = threading.Thread(target=_loop, name="colmap-match-heartbeat", daemon=True)
    thread.start()
    return stop_ev, thread


def _signal_group(pid: int, signal_name: str) -> None:
    """Signal the process group led by `pid`. Windows has none; there Rust's Job Object ends the tree."""
    if hasattr(os, "killpg"):
        try:
            os.killpg(pid, getattr(signal, signal_name))
        except (ProcessLookupError, PermissionError):
            pass  # Already gone, or not a group leader yet.


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    assert parent is not None
    parent.join()
    _signal_group(os.getpid(), "SIGKILL")
    os._exit(1)


def _reconstruct_child(
    sender: Any, submission: dict[str, Any], inputs_dir: Path, output_dir: Path, install_missing: bool
) -> None:
    if hasattr(os, "setsid"):
        os.setsid()  # Lets the parent end this process together with anything it starts.
    # In its own group, this process no longer gets the signals that end the parent's.
    threading.Thread(target=_exit_with_parent, name="exit-with-parent", daemon=True).start()
    lock = threading.Lock()  # The matching heartbeat emits from its own thread.

    def _send(kind: str, payload: Any) -> None:
        with lock:
            sender.send((kind, payload))

    def _emit(event: dict[str, Any]) -> None:
        _send("event", event)

    try:
        summary = run_reconstruct_job(
            submission,
            inputs_dir=inputs_dir,
            output_dir=output_dir,
            emit_fn=_emit,
            ensure_packages_fn=(
                (lambda pkgs: ensure_packages(pkgs, emit_fn=_emit)) if install_missing else None
            ),
        )
        _send("summary", summary)
    except Exception as exc:
        _send("error", (str(exc), traceback.format_exc()))


def _run_reconstruct_in_child(
    submission: dict[str, Any],
    *,
    inputs_dir: Path,
    output_dir: Path,
    emit_fn: Callable[[dict[str, Any]], Any],
    install_missing: bool,
    cancel_ev: threading.Event,
) -> dict[str, Any]:
    """Run COLMAP in its own process, because one of its calls can take hours and cannot be interrupted."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(
        target=_reconstruct_child,
        args=(sender, submission, inputs_dir, output_dir, install_missing),
        daemon=True,
    )
    child.start()
    sender.close()  # Otherwise a dead child would never read as end-of-file.
    try:
        while True:
            _raise_if_stopped(cancel_ev)
            if not receiver.poll(0.2):
                # A process COLMAP started can hold the pipe open after COLMAP itself died.
                if child.is_alive() or receiver.poll():
                    continue
                raise EOFError
            kind, payload = receiver.recv()
            if kind == "event":
                emit_fn(payload)
            elif kind == "summary":
                return payload
            else:
                detail, child_traceback = payload
                raise RuntimeError(detail) from RuntimeError(child_traceback)
    except (EOFError, BrokenPipeError):  # Windows reports a dead child as a broken pipe.
        child.join(timeout=2)
        raise RuntimeError(f"COLMAP stopped unexpectedly (exit code {child.exitcode})") from None
    finally:
        _signal_group(child.pid, "SIGTERM")
        child.terminate()
        child.join(timeout=1)
        _signal_group(child.pid, "SIGKILL")
        child.kill()
        child.join(timeout=2)
        receiver.close()


def run_reconstruct_job(
    submission: dict[str, Any],
    *,
    inputs_dir: Path,
    output_dir: Path,
    emit_fn: Callable[[dict[str, Any]], Any],
    query_gpu_fn: Callable[[], dict[str, Any]] = query_nvidia_gpu,
    ensure_packages_fn: Callable[[Sequence[str]], None] | None = None,
    write_sparse_snapshot_fn: Callable[[Path, Any], None] = _default_write_sparse_snapshot,
    cancel_ev: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute COLMAP/GLOMAP sparse reconstruction and emit NDJSON progress + artifacts.

    With `cancel_ev` the work runs in a child process that setting the event terminates.
    """
    if cancel_ev is not None:
        return _run_reconstruct_in_child(
            submission,
            inputs_dir=inputs_dir,
            output_dir=output_dir,
            emit_fn=emit_fn,
            install_missing=ensure_packages_fn is not None,
            cancel_ev=cancel_ev,
        )
    if ensure_packages_fn is not None:
        ensure_packages_fn(["pycolmap-cuda12", "numpy"])
    import numpy as np
    import pycolmap

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = submission["reconstructionConfig"]
    solver = str(cfg.get("solver", "glomap")).lower()
    require_solver(pycolmap, solver)
    matcher = str(cfg.get("matcher", "exhaustive")).lower()
    images_dir = inputs_dir / "capture"
    db_path = output_dir / "database.db"
    sparse_root = output_dir / "sparse"
    sparse_root.mkdir(parents=True, exist_ok=True)
    image_names = list_capture_images(images_dir)
    total_images = len(image_names)
    t0 = time.monotonic()

    device = (
        pycolmap.Device.cuda
        if getattr(pycolmap, "has_cuda", False) and hasattr(pycolmap, "Device")
        else pycolmap.Device.auto
    )
    emit_fn(
        {
            "kind": "progress",
            "phase": "reconstructing",
            "subphase": "extract",
            "detail": f"Extracting SIFT features for {total_images} images on GPU",
            "current": 0,
            "total": 3,
            "reconstruction": {
                "solver": solver,
                "stageName": "feature_extraction",
                "registeredImages": 0,
                "totalImages": total_images,
            },
            "gpu": query_gpu_fn(),
        }
    )
    group_models = extract_features_grouped(
        pycolmap,
        db_path,
        images_dir,
        cfg,
        image_names=image_names,
        device=device,
    )

    pairs_path: Path | None = None
    match_detail = f"Running {matcher} GPU matching"
    if matcher == "pairs":
        pairs_path, pair_count = resolve_match_pairs_file(submission, inputs_dir, images_dir)
        match_detail = f"Running custom pairs matching ({pair_count} pairs)"
    emit_fn(
        {
            "kind": "progress",
            "phase": "reconstructing",
            "subphase": f"match:{matcher}",
            "detail": match_detail,
            "current": 1,
            "total": 3,
            "reconstruction": {
                "solver": solver,
                "stageName": "matching",
                "registeredImages": 0,
                "totalImages": total_images,
            },
            "gpu": query_gpu_fn(),
        }
    )
    stop_heartbeat, heartbeat_thread = start_matching_heartbeat(
        db_path=db_path,
        solver=solver,
        matcher=matcher,
        total_images=total_images,
        emit_fn=emit_fn,
        query_gpu_fn=query_gpu_fn,
    )
    try:
        if matcher == "pairs":
            assert pairs_path is not None
            run_custom_pairs_matching(
                pycolmap,
                db_path,
                pairs_path,
                use_gpu=bool(cfg.get("useGpu", True)),
                device=device,
            )
        elif matcher == "sequential":
            pycolmap.match_sequential(str(db_path), device=device)
        else:
            run_two_stage_exhaustive_matching(
                pycolmap, db_path, use_gpu=bool(cfg.get("useGpu", True)), device=device
            )
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=2.0)

    emit_fn(
        {
            "kind": "progress",
            "phase": "reconstructing",
            "subphase": f"map:{solver}",
            "detail": f"Running {solver.upper()} mapper",
            "current": 2,
            "total": 3,
            "gpu": query_gpu_fn(),
        }
    )
    maps = run_mapping(
        pycolmap,
        db_path,
        images_dir,
        sparse_root,
        solver,
        on_warning=lambda detail: emit_fn(
            {"kind": "warning", "phase": "reconstructing", "subphase": f"map:{solver}", "detail": detail}
        ),
    )
    if not maps:
        raise RuntimeError("No sparse model reconstructed")

    kept = clusters_to_keep(maps)
    best = kept[0]
    clusters = [cluster_stats(index, model) for index, model in enumerate(kept)]
    # Renumbered largest first, so `sparse/0` is always the one to use when only one is wanted.
    kept_dir = output_dir / "sparse_kept"
    for index, model in enumerate(kept):
        cluster_dir = kept_dir / str(index)
        cluster_dir.mkdir(parents=True, exist_ok=True)
        model.write_binary(str(cluster_dir))
        model.write_text(str(cluster_dir))

    if best.num_points3D() > 0:
        pts = np.array([[*p.xyz, *p.color] for p in best.points3D.values()], dtype=np.float32)
        snap_path = output_dir / "sparse_preview.ply"
        write_sparse_snapshot_fn(snap_path, pts)
        emit_fn(
            {
                "kind": "artifact",
                "phase": "exporting",
                "detail": f"Sparse point preview ready ({pts.shape[0]} pts)",
                "remoteArtifact": {
                    "kind": "sparse-snapshot",
                    "label": "sparse_preview.ply",
                    "remotePath": str(snap_path),
                    "contentType": "application/octet-stream",
                },
            }
        )

    bundle = output_dir / "reconstruction-bundle.tar"
    with tarfile.open(bundle, "w") as tar:
        tar.add(kept_dir, arcname="sparse")

    emit_fn(
        {
            "kind": "artifact",
            "phase": "exporting",
            "detail": "Sparse reconstruction bundle ready",
            "remoteArtifact": {
                "kind": "reconstruction-bundle",
                "label": "reconstruction-bundle.tar",
                "remotePath": str(bundle),
                "contentType": "application/x-tar",
            },
        }
    )

    camera_groups = compute_camera_group_stats(best, image_names, group_models=group_models)
    for grp_stat in camera_groups:
        if grp_stat["totalImages"] > 0 and grp_stat["registeredImages"] == 0:
            emit_fn(
                {
                    "kind": "warning",
                    "phase": "reconstructing",
                    "subphase": "group_unregistered",
                    "detail": (
                        f"Camera group {grp_stat['group']!r} registered "
                        f"0/{grp_stat['totalImages']} images"
                    ),
                }
            )

    recon_summary = {
        "solver": solver,
        "stageName": "completed",
        "registeredImages": int(best.num_reg_images()),
        "totalImages": total_images,
        "sparsePointCount": int(best.num_points3D()),
        "meanReprojectionError": clusters[0]["meanReprojectionError"],
        "clusters": clusters,
        "cameraGroups": camera_groups,
    }
    sizes = " + ".join(str(cluster["registeredImages"]) for cluster in clusters)
    emit_fn(
        {
            "kind": "finished",
            "phase": "completed",
            "detail": (
                f"{solver.upper()} registered {sizes} of {total_images} images in {len(clusters)} "
                f"cluster{'' if len(clusters) == 1 else 's'} in {round(time.monotonic() - t0, 1)}s"
            ),
            "reconstruction": recon_summary,
        }
    )
    return recon_summary


def run_train_job(
    submission: dict[str, Any],
    *,
    inputs_dir: Path,
    output_dir: Path,
    emit_fn: Callable[[dict[str, Any]], Any],
    query_gpu_fn: Callable[[], dict[str, Any]] = query_nvidia_gpu,
    ensure_packages_fn: Callable[[Sequence[str]], None] | None = None,
    ensure_cuda_arch_fn: Callable[[], None] = ensure_cuda_arch_env,
    final_ply_prefix: str = "gsplat",
    finished_detail_suffix: str = "on GPU",
    checkpoints: CheckpointSync | None = None,
    cancel_ev: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute unified gsplat MCMC training and emit NDJSON progress + preview/final artifacts."""
    if ensure_packages_fn is not None:
        ensure_packages_fn(["pycolmap", "gsplat", "pytorch-msssim", "pillow"])
    _raise_if_stopped(cancel_ev)
    ensure_cuda_arch_fn()

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = submission["trainingConfig"]
    iters = int(cfg.get("iterations", 10_000))
    cap = int(cfg.get("maxSplats", 3_000_000))
    preview_interval = max(100, int(cfg.get("previewIntervalSteps", 1000)))
    preview_max_splats = int(cfg.get("previewMaxSplats", 100_000))
    render_interval = max(100, int(cfg.get("previewRenderIntervalSteps", 500)))
    max_res = int(cfg.get("maxResolution", 0) or 0)
    render_mode = str(cfg.get("renderMode") or "default").lower()
    eval_split_every = max(0, int(cfg.get("evalSplitEvery") or 0))

    sparse_dir = locate_sparse_model(inputs_dir / "reconstruction")

    def _on_progress(info: dict[str, Any]) -> None:
        eval_psnr = info.get("evalPsnr")
        held_out = f" · held-out {eval_psnr} dB" if eval_psnr is not None else ""
        emit_fn(
            {
                "kind": "progress",
                "phase": "training",
                "subphase": "gsplat",
                "detail": (
                    f"Step {info['currentStep']} / {info['totalSteps']} "
                    f"· loss {info['loss']:.4f} · PSNR {info['psnr']} dB{held_out}"
                ),
                "current": info["currentStep"],
                "total": info["totalSteps"],
                "training": {
                    "backendName": "gsplat-cuda",
                    "currentStep": info["currentStep"],
                    "totalSteps": info["totalSteps"],
                    "activeSplatCount": info["activeSplatCount"],
                    "maxSplatCount": info["maxSplatCount"],
                    "stepsPerSecond": info["stepsPerSecond"],
                    "elapsedSeconds": info["elapsedSeconds"],
                    "loss": info["loss"],
                    "psnr": info["psnr"],
                    **({"evalPsnr": eval_psnr} if eval_psnr is not None else {}),
                },
                "gpu": query_gpu_fn(),
            }
        )

    def _on_preview_render(render_path: Path, step: int, camera_name: str, psnr_r: float) -> None:
        emit_fn(
            {
                "kind": "artifact",
                "phase": "training",
                "detail": f"Preview render at step {step} (PSNR {psnr_r} dB)",
                "remoteArtifact": {
                    "kind": "preview-render",
                    "label": render_path.name,
                    "remotePath": str(render_path),
                    "contentType": "image/jpeg",
                    "step": step,
                    "cameraName": camera_name,
                    "psnr": psnr_r,
                },
            }
        )

    def _on_preview_splat(prev_path: Path, step: int) -> None:
        emit_fn(
            {
                "kind": "artifact",
                "phase": "training",
                "detail": f"Preview splat ready at step {step}",
                "remoteArtifact": {
                    "kind": "preview-splat",
                    "label": prev_path.name,
                    "remotePath": str(prev_path),
                    "step": step,
                },
            }
        )

    outcome = run_gsplat_training(
        sparse_dir=sparse_dir,
        images_dir=inputs_dir / "capture",
        undistort_dir=output_dir / "undistorted",
        output_dir=output_dir,
        final_ply_name=f"{final_ply_prefix}_{iters}.ply",
        iterations=iters,
        max_splats=cap,
        preview_interval=preview_interval,
        preview_max_splats=preview_max_splats,
        render_interval=render_interval,
        max_resolution=max_res,
        render_mode=render_mode,
        on_undistort_progress=lambda detail: emit_fn(
            {"kind": "progress", "phase": "training", "subphase": "undistort", "detail": detail}
        ),
        on_progress=_on_progress,
        on_preview_render=_on_preview_render,
        on_preview_splat=_on_preview_splat,
        eval_split_every=eval_split_every,
        checkpoint_interval=checkpoints.dropbox.checkpoint_interval_steps if checkpoints else 0,
        on_checkpoint=checkpoints.save if checkpoints else None,
        on_warning=lambda detail: emit_fn({"kind": "warning", "phase": "training", "detail": detail}),
        cancel_ev=cancel_ev,
    )
    if outcome["cancelled"]:
        raise JobStopped
    final_ply: Path = outcome["finalPly"]
    emit_fn(
        {
            "kind": "artifact",
            "phase": "exporting",
            "detail": "Final trained PLY ready",
            "remoteArtifact": {
                "kind": "splat-ply",
                "label": final_ply.name,
                "remotePath": str(final_ply),
                "step": iters,
            },
        }
    )
    emit_fn(
        {
            "kind": "finished",
            "phase": "completed",
            "detail": f"Trained {iters} steps {finished_detail_suffix}",
        }
    )
    return outcome


def run_refine_job(
    submission: dict[str, Any],
    *,
    inputs_dir: Path,
    output_dir: Path,
    emit_fn: Callable[[dict[str, Any]], Any],
    query_gpu_fn: Callable[[], dict[str, Any]] = query_nvidia_gpu,
    ensure_packages_fn: Callable[[Sequence[str]], None] | None = None,
    ensure_cuda_arch_fn: Callable[[], None] = ensure_cuda_arch_env,
    supported_models: Collection[str] | None = None,
    runtime_label: str = "GPU",
    final_ply_prefix: str = "refined",
    cancel_ev: threading.Event | None = None,
) -> dict[str, Any]:
    """24 GB L4 safe sequential refine pipeline (Phase A Render -> Phase B Enhance -> Phase C Distill)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = submission["refineConfig"]
    mode = str(cfg["mode"])
    model_id = str(cfg["model"])
    strength = str(cfg.get("strength", "balanced"))
    total_steps = int(cfg.get("distillSteps", 1500))
    anchor_weight = float(cfg.get("anchorRealViewWeight", 0.7))
    preview_interval = max(1, int(cfg.get("previewIntervalSteps", 250)))
    surface_constraints = list(cfg.get("surfaceConstraints") or [])
    meters_per_unit = cfg.get("metersPerSourceUnit")
    target_cameras = list(cfg.get("targetCameras") or [])
    repair_region = list(cfg.get("repairRegion") or [])

    if supported_models is not None and model_id not in supported_models:
        raise RuntimeError(
            f"Refine model {model_id!r} is not implemented in {runtime_label} runtime "
            f"(supported: {sorted(supported_models)})"
        )

    if ensure_packages_fn is not None:
        ensure_packages_fn(
            [
                "pycolmap",
                "gsplat",
                "pytorch-msssim",
                "pillow",
                "diffusers",
                "transformers",
                "accelerate",
                "peft",
                "einops",
            ]
        )
    _raise_if_stopped(cancel_ev)

    import pycolmap
    from PIL import Image

    ensure_cuda_arch_fn()

    splat_entry = next((f for f in submission.get("files", []) if f.get("role") == "splat"), None)
    if splat_entry is None:
        raise FileNotFoundError("Missing declared splat .ply input in submission")
    splat_root = (inputs_dir / "splat").resolve()
    input_ply = (splat_root / splat_entry["relativePath"]).resolve()
    if input_ply == splat_root or splat_root not in input_ply.parents or not input_ply.is_file():
        raise FileNotFoundError(f"Splat .ply file not found: {splat_entry['relativePath']!r}")

    emit_fn(
        {
            "kind": "loading",
            "phase": "refining",
            "subphase": "refine:load",
            "detail": f"Loading {splat_entry['relativePath']} directly into gsplat tensors",
        }
    )
    cpu_params, sh_deg = load_ply_to_gsplat_params(input_ply, device="cpu")
    initial_count = int(cpu_params["means"].shape[0])

    sparse_dir = locate_sparse_model(inputs_dir / "reconstruction")
    work_dir = output_dir / "refine_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    colmap_model, images_dir = undistort_colmap_to_pinhole(
        pycolmap,
        sparse_dir,
        inputs_dir / "capture",
        work_dir / "undistorted",
        on_progress=lambda detail: emit_fn(
            {"kind": "progress", "phase": "refining", "subphase": "refine:undistort", "detail": detail}
        ),
    )

    frames: list[dict[str, Any]] = []
    for img in sorted(colmap_model.images.values(), key=lambda x: x.name):
        p = safe_image_path(images_dir, img.name)
        if p is None:
            continue
        cam = colmap_model.cameras[img.camera_id]
        with Image.open(p) as hdr:
            w, h = hdr.size
        fx, fy, cx, cy = camera_intrinsics(cam, w, h, strict_pinhole=True)
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        rot = pose.rotation.matrix()
        tr = pose.translation
        w2c = [
            [float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), float(tr[0])],
            [float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), float(tr[1])],
            [float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), float(tr[2])],
            [0.0, 0.0, 0.0, 1.0],
        ]
        frames.append(
            {
                "name": img.name,
                "path": p,
                "width": w,
                "height": h,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "worldToCamera": w2c,
            }
        )
    if not frames:
        raise RuntimeError("No capture reference frames matched the reconstruction model")

    train_indices, holdout_indices = split_holdout_indices(len(frames), holdout_stride=8)
    train_frames = [frames[i] for i in train_indices]
    holdout_frames = [frames[i] for i in holdout_indices]

    if mode == "fill_angles":
        rounds_cands = build_fill_angles_trajectories(
            train_frames, target_cameras, rounds=(1.0 / 3.0, 2.0 / 3.0, 1.0)
        )
    elif repair_region:
        # Only the brushed area is taught, so only the photos that show it are needed beside it.
        train_frames = cameras_seeing_region(repair_region, train_frames) or train_frames
        rounds_cands = [build_brush_cameras(target_cameras, repair_region, train_frames, max_candidates=12)]
    else:
        rounds_cands = [
            build_repair_candidate_cameras(
                train_frames, surface_constraints=surface_constraints, max_candidates=24
            )
        ]

    def _emit_vram_checkpoint(phase_label: str) -> dict[str, int]:
        peak_bytes = get_cuda_vram_stats()["peakAllocatedBytes"]
        clear_cuda_cache()
        post_bytes = get_cuda_vram_stats()["allocatedBytes"]
        emit_fn(
            {
                "kind": "log",
                "phase": "refining",
                "subphase": f"refine:vram:{phase_label}",
                "detail": (
                    f"VRAM after {phase_label}: peak={peak_bytes / (1024 ** 2):.1f} MiB, "
                    f"post={post_bytes / (1024 ** 2):.1f} MiB"
                ),
            }
        )
        return {"peakAllocatedBytes": peak_bytes, "postPhaseAllocatedBytes": post_bytes}

    def _warn_backoff(phase_name: str, old_r: int, new_r: int) -> None:
        emit_fn(
            {
                "kind": "warning",
                "phase": "refining",
                "detail": f"CUDA OOM in {phase_name} at {old_r}px; backing off to {new_r}px",
            }
        )

    def _warn_fallback(phase_name: str, res: int) -> None:
        emit_fn(
            {
                "kind": "warning",
                "phase": "refining",
                "detail": (
                    f"CUDA OOM in {phase_name} at {res}px; "
                    "falling back to chunked-camera / smaller-active-region mode"
                ),
            }
        )

    working_res = 1600

    def _eval_holdout_with_config(
        eval_params: dict[str, Any],
        phase_label: str,
        start_res: int,
        force_chunked: bool,
    ) -> tuple[float | None, tuple[int, bool]]:
        used_chunked = bool(force_chunked)

        def _mark_fallback(res: int) -> None:
            nonlocal used_chunked
            used_chunked = True
            _warn_fallback(phase_label, res)

        if force_chunked:
            val, final_res = run_with_oom_resolution_backoff(
                lambda res: cuda_eval_holdout(eval_params, holdout_frames, sh_deg, res, chunked_camera=True),
                initial_resolution=start_res,
                min_resolution=512,
                on_backoff=lambda o, n: _warn_backoff(phase_label, o, n),
            )
            return val, (final_res, True)

        val, final_res = run_with_oom_resolution_backoff(
            lambda res: cuda_eval_holdout(eval_params, holdout_frames, sh_deg, res, chunked_camera=False),
            initial_resolution=start_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff(phase_label, o, n),
            fallback_fn=lambda res: cuda_eval_holdout(eval_params, holdout_frames, sh_deg, res, chunked_camera=True),
            on_fallback=_mark_fallback,
        )
        return val, (final_res, used_chunked)

    reset_cuda_peak_memory_stats()
    baseline_psnr, baseline_eval_cfg = _eval_holdout_with_config(
        cpu_params, "baseline eval", working_res, False
    )
    working_res = baseline_eval_cfg[0]
    _emit_vram_checkpoint("baseline_eval")
    _raise_if_stopped(cancel_ev)

    num_rounds = max(1, len(rounds_cands))
    steps_per_round = max(1, total_steps // num_rounds)
    plane_weight = {"conservative": 0.05, "balanced": 0.15, "aggressive": 0.30}.get(strength, 0.15)
    global_step = 0
    real_step_cursor = 0
    enhanced_step_cursor = 0
    void_fracs: list[float] = []
    t0 = time.monotonic()

    def _on_distill_progress(info: dict[str, Any]) -> None:
        emit_fn(
            {
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:distill",
                "detail": (
                    f"Round {info['roundIdx'] + 1}/{info['numRounds']} step "
                    f"{info['currentStep']}/{info['totalSteps']} · loss {info['loss']:.4f}"
                ),
                "current": info["currentStep"],
                "total": info["totalSteps"],
                "training": {
                    "backendName": f"gsplat-refine:{info['modelId']}",
                    "currentStep": info["currentStep"],
                    "totalSteps": info["totalSteps"],
                    "activeSplatCount": info["activeSplatCount"],
                    "maxSplatCount": info["maxSplatCount"],
                    "stepsPerSecond": info["stepsPerSecond"],
                    "elapsedSeconds": info["elapsedSeconds"],
                    "loss": info["loss"],
                },
                "gpu": query_gpu_fn(),
            }
        )

    def _on_preview_splat(prev_path: Path, step: int) -> None:
        emit_fn(
            {
                "kind": "artifact",
                "phase": "refining",
                "detail": f"Refine preview splat at step {step}",
                "remoteArtifact": {
                    "kind": "preview-splat",
                    "label": prev_path.name,
                    "remotePath": str(prev_path),
                    "step": step,
                },
            }
        )

    def _on_preview_render(render_path: Path, step: int, cam_label: str) -> None:
        emit_fn(
            {
                "kind": "artifact",
                "phase": "refining",
                "detail": f"Refine preview render at step {step}",
                "remoteArtifact": {
                    "kind": "preview-render",
                    "label": render_path.name,
                    "remotePath": str(render_path),
                    "contentType": "image/jpeg",
                    "step": step,
                    "cameraName": cam_label,
                },
            }
        )

    def _phase_a(ri: int, cands: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal working_res
        emit_fn(
            {
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:render",
                "detail": f"Round {ri + 1}/{num_rounds} Phase A: rendering {len(cands)} candidate views",
                "current": ri,
                "total": num_rounds,
                "gpu": query_gpu_fn(),
            }
        )
        r_dir = work_dir / f"round_{ri}" / "render"
        r_dir.mkdir(parents=True, exist_ok=True)
        reset_cuda_peak_memory_stats()
        (rendered_items, round_voids), working_res = run_with_oom_resolution_backoff(
            lambda res: cuda_phase_a_render(cpu_params, cands, sh_deg, r_dir, res, cancel_ev, chunked_camera=False),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("render", o, n),
            fallback_fn=lambda res: cuda_phase_a_render(cpu_params, cands, sh_deg, r_dir, res, cancel_ev, chunked_camera=True),
            on_fallback=lambda r: _warn_fallback("render", r),
        )
        void_fracs.extend(round_voids)
        _emit_vram_checkpoint(f"round_{ri}_render")
        return rendered_items

    def _phase_b(ri: int, rendered_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal working_res
        emit_fn(
            {
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:enhance",
                "detail": (
                    f"Round {ri + 1}/{num_rounds} Phase B: enhancing "
                    f"{len(rendered_items)} views with {model_id} (bf16)"
                ),
                "current": ri,
                "total": num_rounds,
                "gpu": query_gpu_fn(),
            }
        )
        e_dir = work_dir / f"round_{ri}" / "enhanced"
        e_dir.mkdir(parents=True, exist_ok=True)
        reset_cuda_peak_memory_stats()
        enhanced_items, working_res = run_with_oom_resolution_backoff(
            lambda res: cuda_phase_b_enhance(
                model_id, rendered_items, train_frames, e_dir, mode=mode, strength=strength, max_res=res,
                cancel_ev=cancel_ev, low_vram=False,
            ),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("enhance", o, n),
            fallback_fn=lambda res: cuda_phase_b_enhance(
                model_id, rendered_items, train_frames, e_dir, mode=mode, strength=strength, max_res=res,
                cancel_ev=cancel_ev, low_vram=True,
            ),
            on_fallback=lambda r: _warn_fallback("enhance", r),
        )
        _emit_vram_checkpoint(f"round_{ri}_enhance")
        return enhanced_items

    def _phase_c_layer(ri: int, enhanced_items: list[dict[str, Any]]) -> dict[str, Any]:
        """Repairs go in as new splats behind the captured ones, which keep their place, shape and color."""
        nonlocal cpu_params, working_res, global_step

        def _progress(info: dict[str, Any]) -> None:
            _on_distill_progress(
                {
                    **info,
                    "roundIdx": ri,
                    "numRounds": num_rounds,
                    "modelId": model_id,
                    "activeSplatCount": initial_count + info["activeSplatCount"],
                    "maxSplatCount": None,
                    "elapsedSeconds": round(time.monotonic() - t0, 1),
                }
            )

        reset_cuda_peak_memory_stats()
        (layer, visibility, summary), working_res = run_with_oom_resolution_backoff(
            lambda res: cuda_train_repair_layer(
                base=cpu_params,
                sh_degree=sh_deg,
                real_frames=train_frames,
                repaired=enhanced_items,
                region=repair_region,
                steps=total_steps,
                max_res=res,
                on_progress=_progress,
                cancel_ev=cancel_ev,
            ),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("repair", o, n),
        )
        cpu_params = merge_layer(cpu_params, layer, visibility)
        global_step += int(summary["steps"])
        _emit_vram_checkpoint(f"round_{ri}_distill")
        return summary

    def _phase_c(ri: int, enhanced_items: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal cpu_params, working_res, global_step, real_step_cursor, enhanced_step_cursor
        round_steps = (total_steps - global_step) if ri == num_rounds - 1 else steps_per_round
        reset_cuda_peak_memory_stats()
        (updated_cpu, summary), working_res = run_with_oom_resolution_backoff(
            lambda res: cuda_phase_c_distill(
                cpu_params=cpu_params,
                sh_degree=sh_deg,
                initial_splat_count=initial_count,
                train_frames=train_frames,
                enhanced_records=enhanced_items,
                round_idx=ri,
                num_rounds=num_rounds,
                round_steps=round_steps,
                global_step_start=global_step,
                total_distill_steps=total_steps,
                anchor_weight=anchor_weight,
                preview_interval=preview_interval,
                surface_constraints=surface_constraints,
                meters_per_unit=meters_per_unit,
                strength_plane_weight=plane_weight,
                model_id=model_id,
                max_res=res,
                t0=t0,
                cancel_ev=cancel_ev,
                active_region_fallback=False,
                real_step_start=real_step_cursor,
                enhanced_step_start=enhanced_step_cursor,
                preview_dir=output_dir,
                on_progress=_on_distill_progress,
                on_preview_splat=_on_preview_splat,
                on_preview_render=_on_preview_render,
            ),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("distill", o, n),
            fallback_fn=lambda res: cuda_phase_c_distill(
                cpu_params=cpu_params,
                sh_degree=sh_deg,
                initial_splat_count=initial_count,
                train_frames=train_frames,
                enhanced_records=enhanced_items,
                round_idx=ri,
                num_rounds=num_rounds,
                round_steps=round_steps,
                global_step_start=global_step,
                total_distill_steps=total_steps,
                anchor_weight=anchor_weight,
                preview_interval=preview_interval,
                surface_constraints=surface_constraints,
                meters_per_unit=meters_per_unit,
                strength_plane_weight=plane_weight,
                model_id=model_id,
                max_res=res,
                t0=t0,
                cancel_ev=cancel_ev,
                active_region_fallback=True,
                real_step_start=real_step_cursor,
                enhanced_step_start=enhanced_step_cursor,
                preview_dir=output_dir,
                on_progress=_on_distill_progress,
                on_preview_splat=_on_preview_splat,
                on_preview_render=_on_preview_render,
            ),
            on_fallback=lambda r: _warn_fallback("distill", r),
        )
        cpu_params = updated_cpu
        global_step += int(summary["steps"])
        real_step_cursor += int(summary["realSteps"])
        enhanced_step_cursor += int(summary["enhancedSteps"])
        _emit_vram_checkpoint(f"round_{ri}_distill")
        return summary

    execute_sequential_refine_rounds(
        rounds_candidates=rounds_cands,
        render_phase=_phase_a,
        enhance_phase=_phase_b,
        distill_phase=_phase_c_layer if mode == "repair_artifacts" else _phase_c,
        clear_cache=clear_cuda_cache,
        is_cancelled=cancel_ev.is_set if cancel_ev is not None else None,
    )
    _raise_if_stopped(cancel_ev)

    def _eval_post_at(target_res: int, target_chunked: bool) -> tuple[float | None, tuple[int, bool]]:
        start_r = min(working_res, target_res) if not target_chunked else target_res
        return _eval_holdout_with_config(cpu_params, "post-refine eval", start_r, target_chunked)

    def _reeval_baseline_at(target_res: int, target_chunked: bool) -> tuple[float | None, tuple[int, bool]]:
        base_params, base_sh = load_ply_to_gsplat_params(input_ply, device="cpu")
        try:
            if base_sh != sh_deg:
                base_sh = sh_deg
            return _eval_holdout_with_config(base_params, "baseline re-eval", target_res, target_chunked)
        finally:
            del base_params
            clear_cuda_cache()

    reset_cuda_peak_memory_stats()
    baseline_psnr, refined_psnr, final_eval_cfg = reconcile_matched_holdout_eval(
        baseline_psnr=baseline_psnr,
        baseline_config=baseline_eval_cfg,
        eval_post=_eval_post_at,
        eval_baseline_at=_reeval_baseline_at,
        on_reeval_baseline=lambda old_cfg, new_cfg: emit_fn(
            {
                "kind": "log",
                "phase": "refining",
                "subphase": "refine:eval_reconcile",
                "detail": (
                    f"Re-evaluating baseline holdout PSNR at {new_cfg[0]}px "
                    f"(chunked={new_cfg[1]}) to match post-refine eval "
                    f"(was {old_cfg[0]}px, chunked={old_cfg[1]})"
                ),
            }
        ),
    )
    working_res = final_eval_cfg[0]
    _emit_vram_checkpoint("post_eval")

    delta = (
        round(refined_psnr - baseline_psnr, 2)
        if (refined_psnr is not None and baseline_psnr is not None)
        else None
    )
    mean_void = round(sum(void_fracs) / len(void_fracs), 4) if void_fracs else 0.0
    emit_fn(
        {
            "kind": "eval",
            "phase": "refining",
            "subphase": "refine:eval",
            "detail": (
                f"Holdout eval: {refined_psnr} dB (delta {delta:+.2f} dB)"
                if delta is not None
                else f"Refine completed ({mode})"
            ),
            "eval": {
                "mode": mode,
                "model": model_id,
                "baselineHoldoutPsnr": baseline_psnr,
                "refinedHoldoutPsnr": refined_psnr,
                "psnrDeltaDb": delta,
                "meanVoidFraction": mean_void,
            },
        }
    )

    final_ply = output_dir / f"{final_ply_prefix}_{mode}_{global_step}.ply"
    final_count = save_gsplat_params_to_ply(final_ply, cpu_params, sh_deg)
    emit_fn(
        {
            "kind": "artifact",
            "phase": "exporting",
            "detail": "Final refined PLY ready",
            "remoteArtifact": {
                "kind": "splat-ply",
                "label": final_ply.name,
                "remotePath": str(final_ply),
                "step": global_step,
                "psnr": refined_psnr,
            },
        }
    )
    emit_fn(
        {
            "kind": "finished",
            "phase": "completed",
            "detail": (
                f"Refined {final_count} splats ({mode} via {model_id}, {global_step} steps) "
                f"on {runtime_label} GPU"
            ),
        }
    )
    return {
        "splatCount": final_count,
        "steps": global_step,
        "finalPly": final_ply,
        "baselineHoldoutPsnr": baseline_psnr,
        "refinedHoldoutPsnr": refined_psnr,
        "psnrDeltaDb": delta,
        "meanVoidFraction": mean_void,
    }


def _load_dropbox(
    submission: dict[str, Any], job_dir: Path, *, emit_fn: Callable[[dict[str, Any]], Any]
) -> DriveDropbox | None:
    """Read `driveDropbox` from the submission, or from `kernel-job-input.json` beside it."""
    raw = submission.get("driveDropbox")
    try:
        kernel_input = job_dir / "kernel-job-input.json"
        if raw is None and kernel_input.is_file():
            raw = json.loads(kernel_input.read_text(encoding="utf-8")).get("driveDropbox")
        dropbox = parse_dropbox(raw)
        attempt_id = submission.get("attemptId")
        if dropbox is not None and dropbox.attempt_id is None and isinstance(attempt_id, str):
            dropbox = replace(dropbox, attempt_id=attempt_id)
        return dropbox
    except Exception as exc:
        emit_dropbox_warning(emit_fn, f"Google Drive drop-box is off: {exc}", phase="loading")
        return None


def _scalar_metrics(outcome: Any) -> dict[str, Any]:
    """Keep the plain numbers from a stage result for the drop-box manifest."""
    if not isinstance(outcome, dict):
        return {}
    return {
        key: value
        for key, value in outcome.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _resolve_artifact(remote_path: Any, output_dir: Path) -> Path:
    path = Path(os.path.realpath(remote_path))
    if Path(os.path.realpath(output_dir)) not in path.parents:
        raise ValueError("not inside the output folder")
    return path


def _with_checksum(artifact: dict[str, Any], path: Path) -> dict[str, Any]:
    """Add `sha256` and `byteCount` of the resolved `path`. Raises unless it is a regular file."""
    with open_regular_file(path) as reader:
        if artifact.get("sha256") and artifact.get("byteCount") is not None:
            return artifact
        digest, byte_count = hashlib.sha256(), 0
        while chunk := reader.read(COPY_CHUNK_BYTES):
            digest.update(chunk)
            byte_count += len(chunk)
    return {**artifact, "sha256": digest.hexdigest(), "byteCount": byte_count}


def write_exit_status(output_dir: Path, exit_code: int, outcome: str, handoff: str = "disabled") -> None:
    """Tell a client that can only download files that the worker is about to exit, and how it went."""
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        output_dir / EXIT_STATUS_NAME,
        {"exitCode": exit_code, "outcome": outcome, "handoff": handoff, "endedAt": utc_now_iso()},
    )


def _remove_stale(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


class _StopWatcher:
    """Sets `cancel_ev` when `CANCEL` appears, and `wall_limit_ev` as well when time runs out."""

    def __init__(
        self,
        output_dir: Path,
        *,
        max_wall_seconds: float,
        poll_seconds: float,
        on_wall_limit: Callable[[], None],
    ) -> None:
        self.cancel_ev = threading.Event()
        self.wall_limit_ev = threading.Event()
        self._cancel_file = output_dir / CANCEL_NAME
        self._max_wall_seconds = max_wall_seconds
        self._poll_seconds = poll_seconds
        self._on_wall_limit = on_wall_limit
        self._started = time.monotonic()
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="stop-watcher", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _check(self) -> None:
        elapsed = time.monotonic() - self._started
        if 0 < self._max_wall_seconds <= elapsed and not self.wall_limit_ev.is_set():
            self.wall_limit_ev.set()
            self._on_wall_limit()
        if self.wall_limit_ev.is_set() or self._cancel_file.exists():
            self.cancel_ev.set()

    def _loop(self) -> None:
        while not self._stop_ev.wait(self._poll_seconds):
            self._check()

    def stop(self) -> None:
        """End the watch after one last check. Later calls do nothing."""
        if self._stop_ev.is_set():
            return
        self._stop_ev.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        self._check()


def run_job_dir(
    *,
    job_dir: Path,
    output_dir: Path,
    events_file: Path | None = None,
    done_file: Path | None = None,
    install_missing: bool = False,
    supported_refine_models: Collection[str] | None = None,
    runtime_label: str = "GPU",
    train_ply_prefix: str = "gsplat",
    refine_ply_prefix: str = "refined",
    max_wall_seconds: float = 0,
    stop_poll_seconds: float = 0.5,
) -> int:
    """Execute one job directory (`submission.json` + inputs) and emit NDJSON events.

    `<output_dir>/CANCEL` or `max_wall_seconds` (0 disables) stops it early. The time limit also
    releases the Colab VM, even if that loses work.
    """
    events_path = events_file if events_file is not None else (output_dir / "events.jsonl")
    writer = EventWriter(events_path=events_path)
    ensure_fn: Callable[[Sequence[str]], None] | None = (
        (lambda pkgs: ensure_packages(pkgs, emit_fn=writer.emit)) if install_missing else None
    )

    exit_code, status = 1, "crashed"
    handoff = "disabled"
    unassign = UnassignOnce()
    # Covers a stage or a Drive copy that hangs at the time limit and never gets to the release below.
    backstop = threading.Timer(
        WALL_LIMIT_BACKSTOP_SECONDS,
        lambda: release_vm_at_wall_limit(None, output_dir, emit_fn=writer.emit, unassign_fn=unassign),
    )
    backstop.daemon = True

    watcher = _StopWatcher(
        output_dir,
        max_wall_seconds=max_wall_seconds,
        poll_seconds=stop_poll_seconds,
        on_wall_limit=backstop.start,
    )
    stage: str | None = None
    job_id = ""
    dropbox: DriveDropbox | None = None
    checkpoints: CheckpointSync | None = None
    drive_marker: str | None = None
    final_artifacts: dict[Path, str] = {}
    latest_preview: Path | None = None
    terminal_event: dict[str, Any] | None = None

    def _emit(event: dict[str, Any]) -> dict[str, Any]:
        nonlocal latest_preview, terminal_event
        # A client may stop the VM as soon as it reads `finished`, so hold it until Drive is done.
        if event.get("kind") == "finished":
            terminal_event = event
            return event
        artifact = event.get("remoteArtifact")
        if isinstance(artifact, dict):
            try:
                path = _resolve_artifact(artifact.get("remotePath"), output_dir)
                event = {**event, "remoteArtifact": _with_checksum(artifact, path)}
            except (OSError, ValueError, TypeError) as exc:
                detail = f"Skipped the artifact {artifact.get('label')}: {exc}"
                return writer.emit({"kind": "warning", "phase": event["phase"], "detail": detail})
            kind = str(artifact["kind"])
            if event.get("phase") == "exporting":
                final_artifacts[path] = kind
            elif kind == "preview-splat":
                latest_preview = path
        return writer.emit(event)

    def _deliver_failure(detail: str, traceback_text: str) -> str | None:
        """Save a failed job's remains. Returns the marker only if the VM holds nothing unique."""
        assert dropbox is not None and checkpoints is not None
        checkpoints.retry_unsaved()
        artifacts = [(kind, path) for path, kind in final_artifacts.items()]
        if latest_preview is not None and latest_preview.is_file():
            artifacts.append(("preview-splat", latest_preview))
        reported = sync_failure_report(
            dropbox,
            artifacts,
            job_id=job_id,
            stage=str(stage),
            error=detail,
            traceback_text=traceback_text,
            checkpoint=checkpoints.saved,
            emit_fn=writer.emit,
        )
        # Other stages leave reusable work, such as a feature database, that is not copied.
        if not reported or stage != "train" or checkpoints.has_unsaved:
            return None
        saved = {path.name for _, path in artifacts}
        leftovers = [
            path.name
            for path in output_dir.glob("*.ply")
            if path.name not in saved and not path.name.startswith("preview_step_")
        ]
        return None if leftovers else FAILURE_NAME

    try:
        try:
            # A file left by an earlier job in this folder must not decide this one.
            for stale in (
                HANDOFF_CLAIM_NAME,
                CLIENT_CLAIM_NAME,
                LEGACY_CLIENT_ACK_NAME,
                CANCEL_NAME,
                EXIT_STATUS_NAME,
            ):
                _remove_stale(output_dir / stale)
            watcher.start()
            sub_path = job_dir / "submission.json"
            if not sub_path.is_file():
                raise FileNotFoundError(f"Missing submission.json in job directory: {job_dir}")
            submission = json.loads(sub_path.read_text(encoding="utf-8"))
            stage = submission.get("stage")
            dropbox = _load_dropbox(submission, job_dir, emit_fn=writer.emit)
            if dropbox is not None:
                checkpoints = CheckpointSync(dropbox, writer.emit)
                job_id = str(submission.get("jobId") or dropbox.directory.name)
            inputs_dir = resolve_inputs_root(job_dir)

            if stage == "reconstruct":
                outcome = run_reconstruct_job(
                    submission,
                    inputs_dir=inputs_dir,
                    output_dir=output_dir,
                    emit_fn=_emit,
                    ensure_packages_fn=ensure_fn,
                    cancel_ev=watcher.cancel_ev,
                )
            elif stage == "train":
                outcome = run_train_job(
                    submission,
                    inputs_dir=inputs_dir,
                    output_dir=output_dir,
                    emit_fn=_emit,
                    ensure_packages_fn=ensure_fn,
                    cancel_ev=watcher.cancel_ev,
                    final_ply_prefix=train_ply_prefix,
                    finished_detail_suffix=f"on {runtime_label} GPU",
                    checkpoints=checkpoints,
                )
            elif stage == "refine":
                outcome = run_refine_job(
                    submission,
                    inputs_dir=inputs_dir,
                    output_dir=output_dir,
                    emit_fn=_emit,
                    ensure_packages_fn=ensure_fn,
                    cancel_ev=watcher.cancel_ev,
                    supported_models=supported_refine_models,
                    runtime_label=runtime_label,
                    final_ply_prefix=refine_ply_prefix,
                )
            else:
                raise ValueError(f"Unsupported job stage: {stage!r}")

            _raise_if_stopped(watcher.cancel_ev)
            if dropbox is not None:
                synced = sync_final_artifacts(
                    dropbox,
                    [(kind, path) for path, kind in final_artifacts.items()],
                    job_id=job_id,
                    stage=stage,
                    metrics=_scalar_metrics(outcome),
                    emit_fn=writer.emit,
                )
                drive_marker = DRIVE_DONE_NAME if synced else None
            watcher.stop()
            _raise_if_stopped(watcher.cancel_ev)
            exit_code, status = 0, "succeeded"
        except Exception as exc:
            status, safe_tb = "failed", ""
            if not isinstance(exc, JobStopped):
                safe_detail = redact_secrets(str(exc))
                safe_tb = redact_secrets(traceback.format_exc())
                sys.stderr.write(safe_tb)
                sys.stderr.flush()
            elif watcher.wall_limit_ev.is_set():
                safe_detail = WALL_LIMIT_DETAIL
            else:
                exit_code, status, safe_detail = 130, "cancelled", "Cancelled by the client."
            terminal_event = {"kind": status, "phase": status, "detail": safe_detail}
            if dropbox is not None:
                drive_marker = _deliver_failure(safe_detail, safe_tb)
        finally:
            watcher.stop()
            if terminal_event is not None:
                writer.emit(terminal_event)
            if done_file is not None:
                done_file.parent.mkdir(parents=True, exist_ok=True)
                done_file.write_text("1", encoding="utf-8")
        # Never release a VM that still holds the only copy of something.
        if dropbox is not None and drive_marker is not None and not watcher.wall_limit_ev.is_set():
            handoff = "interrupted"
            handoff = wait_for_client_claim_or_unassign(
                dropbox,
                output_dir,
                marker_name=drive_marker,
                emit_fn=writer.emit,
                unassign_fn=unassign,
            )
    finally:
        try:
            if watcher.wall_limit_ev.is_set():
                handoff = release_vm_at_wall_limit(
                    dropbox, output_dir, emit_fn=writer.emit, unassign_fn=unassign
                )
        finally:
            # A foreground kernel outlives this job, so nothing may fire in it later.
            backstop.cancel()
            # Last, so a client that sees it knows the kernel is about to be idle.
            write_exit_status(output_dir, exit_code, status, handoff)
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splat-gpu-kernels",
        description="Stateless Python GPU compute kernels for 3DGS reconstruct, train, and refine stages.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a job directory containing submission.json and emit NDJSON events.")
    run_p.add_argument("--job-dir", required=True, type=Path, help="Directory containing submission.json and role inputs.")
    run_p.add_argument("--output-dir", required=True, type=Path, help="Directory for produced artifacts and work files.")
    run_p.add_argument(
        "--events-file",
        "--events-out",
        dest="events_file",
        type=Path,
        default=None,
        help="Path to NDJSON events file (default: <output-dir>/events.jsonl).",
    )
    run_p.add_argument(
        "--done-file",
        type=Path,
        default=None,
        help="Optional sentinel file touched on completion (e.g. DONE).",
    )
    run_p.add_argument(
        "--install-missing",
        action="store_true",
        help="Auto-install missing runtime Python packages (with prebuilt AOT CUDA gsplat wheel manifest).",
    )
    run_p.add_argument(
        "--max-wall-seconds",
        type=float,
        default=0,
        help="Stop the job after this many seconds (default: 0, no limit).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        code = run_job_dir(
            job_dir=args.job_dir,
            output_dir=args.output_dir,
            events_file=args.events_file,
            done_file=args.done_file,
            install_missing=bool(args.install_missing),
            max_wall_seconds=args.max_wall_seconds,
        )
        return code
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
