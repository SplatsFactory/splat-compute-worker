"""CUDA/gsplat MCMC training loop with pinhole undistortion, maxResolution scaling, and on-demand disk streaming."""

from __future__ import annotations

import math
import os
import random
import stat
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator

if TYPE_CHECKING:
    import numpy as np

from ..reconstruct.undistort import camera_intrinsics, safe_image_path, undistort_colmap_to_pinhole
from ..refine.distill import (
    frame_tensor,
    load_frame_array,
    load_frame_tensor_cuda,
    make_gsplat_colors,
    scaled_refine_dims,
)
from ..refine.geometry import split_holdout_indices
from .preview_ply import SH_C0, export_compact_gsplat_preview_ply

MAX_CONSECUTIVE_NON_FINITE_LOSSES = 20
MAX_CONSECUTIVE_OOMS = 5
MIN_TRAIN_FRAMES_WITH_HOLDOUT = 4
DEFAULT_EVAL_INTERVAL_STEPS = 2500
PREVIEW_PLYS_TO_KEEP = 2
# In units of the median camera distance. gsplat's example uses 1.6e-4 times the farthest camera's
# distance, so a few far cameras move every splat too far and the scene falls apart. On photos
# left out of training, larger values scored worse on two real scenes, and half of this scored the same.
MEANS_LR = 8e-5
# Six other real runs never dipped more than 2.7 dB. The run that collapsed fell 9.5 dB and stayed down.
COLLAPSE_SCORES = 12
COLLAPSE_DROP_DB = 5.0


def compute_knn_initial_scales(
    pts_xyz: np.ndarray, *, init_scale: float = 0.1, k: int = 3
) -> np.ndarray:
    """Compute log-space initial isotropic Gaussian scales from average k-NN distances.

    Matches upstream ``gsplat`` MCMC initialization:
    ``dist2_avg = (knn(points, k + 1)[:, 1:] ** 2).mean(dim=-1)``,
    ``dist_avg = sqrt(dist2_avg)``,
    ``scales = log(clamp(dist_avg * init_scale, min=1e-6))``.

    Uses ``scipy.spatial.cKDTree`` when available (fast O(N log N) for 130k+ sparse points)
    and falls back cleanly to chunked vectorized NumPy (or pure Python if NumPy is absent).
    Returns an array of shape ``(N, 3)`` in ``float32`` log-scale space.
    """
    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    has_real_np = (
        np is not None
        and hasattr(np, "asarray")
        and hasattr(np, "partition")
        and hasattr(np, "clip")
        and hasattr(np, "repeat")
    )

    min_scale = 1e-6
    scale_factor = float(init_scale)

    if has_real_np:
        pts = np.asarray(pts_xyz, dtype=np.float64)
        if pts.ndim == 1 and pts.size == 0:
            pts = pts.reshape(0, 3)
        elif pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected pts_xyz with shape (N, 3), got {pts.shape}")
        n_pts = int(pts.shape[0])
        if n_pts == 0:
            return np.empty((0, 3), dtype=np.float32)
        if n_pts == 1 or int(k) <= 0:
            val = math.log(max(min_scale, scale_factor))
            return np.full((n_pts, 3), val, dtype=np.float32)

        k_eff = min(int(k), n_pts - 1)
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(pts)
            dists, _ = tree.query(pts, k=k_eff + 1)
            neighbor_dists = np.asarray(dists, dtype=np.float64)[:, 1:]
            dist2_avg = np.mean(neighbor_dists * neighbor_dists, axis=-1)
        except ImportError:
            centered = pts - pts.mean(axis=0, keepdims=True)
            sq_norms = np.sum(centered * centered, axis=1)
            dist2_avg = np.empty(n_pts, dtype=np.float64)
            chunk_size = 256
            for start in range(0, n_pts, chunk_size):
                end = min(n_pts, start + chunk_size)
                block = centered[start:end]
                d2 = sq_norms[start:end, None] + sq_norms[None, :] - 2.0 * (block @ centered.T)
                np.maximum(d2, 0.0, out=d2)
                rows = np.arange(end - start)
                d2[rows, start + rows] = np.inf
                kth = np.partition(d2, k_eff - 1, axis=1)[:, :k_eff]
                dist2_avg[start:end] = kth.mean(axis=1)

        dist_avg = np.sqrt(np.maximum(dist2_avg, 0.0))
        log_s = np.log(np.clip(dist_avg * scale_factor, min_scale, None)).astype(np.float32)
        return np.repeat(log_s[:, None], 3, axis=1)

    # Pure-Python / mocked-numpy fallback (used in dependency-free unit test environments).
    raw_pts = pts_xyz._data if hasattr(pts_xyz, "_data") else list(pts_xyz)
    n_pts = len(raw_pts)
    if n_pts == 0:
        out_rows: list[list[float]] = []
    elif n_pts == 1 or int(k) <= 0:
        val = math.log(max(min_scale, scale_factor))
        out_rows = [[val, val, val] for _ in range(n_pts)]
    else:
        k_eff = min(int(k), n_pts - 1)
        coords = [(float(p[0]), float(p[1]), float(p[2])) for p in raw_pts]
        dist2_list: list[float]
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(coords)
            dists, _ = tree.query(coords, k=k_eff + 1)
            dist2_list = []
            for row_d in dists:
                nbrs = row_d[1:]
                dist2_list.append(sum(float(d) * float(d) for d in nbrs) / len(nbrs))
        except ImportError:
            dist2_list = []
            for i, (xi, yi, zi) in enumerate(coords):
                d2s = []
                for j, (xj, yj, zj) in enumerate(coords):
                    if i == j:
                        continue
                    dx = xi - xj
                    dy = yi - yj
                    dz = zi - zj
                    d2s.append(dx * dx + dy * dy + dz * dz)
                d2s.sort()
                dist2_list.append(sum(d2s[:k_eff]) / k_eff)

        out_rows = []
        for d2 in dist2_list:
            dist_avg_f = math.sqrt(max(0.0, d2))
            log_val = math.log(max(min_scale, dist_avg_f * scale_factor))
            out_rows.append([log_val, log_val, log_val])

    if np is not None and hasattr(np, "array"):
        return np.array(out_rows, dtype=getattr(np, "float32", None))
    return out_rows  # type: ignore[return-value]


def prepare_training_frames(
    *,
    pycolmap: Any,
    sparse_dir: Path,
    images_dir: Path,
    undistort_dir: Path,
    max_res: int = 0,
    device: str = "cuda",
    on_undistort_progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], Any, float]:
    """Undistort cameras to PINHOLE, read header-only dimensions, apply maxResolution, and normalize poses.

    Returns `(frames, colmap_model, norm_scale)`. Each frame holds ONLY lightweight
    metadata and its file path on disk — pixel data is never preloaded here.
    """
    import torch
    from PIL import Image

    colmap_model, effective_images_dir = undistort_colmap_to_pinhole(
        pycolmap,
        sparse_dir,
        images_dir,
        undistort_dir,
        max_image_size=max_res,
        on_progress=on_undistort_progress,
    )

    frames: list[dict[str, Any]] = []
    for img in sorted(colmap_model.images.values(), key=lambda x: x.name):
        img_path = safe_image_path(effective_images_dir, img.name)
        if img_path is None:
            continue
        cam = colmap_model.cameras[img.camera_id]
        with Image.open(img_path) as hdr:
            orig_w, orig_h = hdr.size
        fx, fy, cx, cy = camera_intrinsics(cam, orig_w, orig_h, strict_pinhole=True)
        rw, rh, scale = scaled_refine_dims(orig_w, orig_h, max_res)
        fx, fy, cx, cy = fx * scale, fy * scale, cx * scale, cy * scale
        K = torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        )
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        w2c = torch.eye(4, dtype=torch.float32, device=device)
        w2c[:3, :3] = torch.from_numpy(pose.rotation.matrix()).float()
        w2c[:3, 3] = torch.from_numpy(pose.translation).float()
        frames.append(
            {
                "name": img.name,
                "path": img_path,
                "K": K,
                "w2c": w2c,
                "w": int(rw),
                "h": int(rh),
            }
        )

    if not frames:
        raise RuntimeError("No training images matched the reconstruction model")
    num_pts = colmap_model.num_points3D() if hasattr(colmap_model, "num_points3D") else len(colmap_model.points3D)
    if num_pts == 0:
        raise RuntimeError("Reconstruction model contains zero 3D sparse points")

    centers = torch.stack([-(f["w2c"][:3, :3].T @ f["w2c"][:3, 3]) for f in frames])
    norm_scale = 1.0 / max(1e-4, float((centers - centers.mean(0)).norm(dim=1).median()))
    for fr in frames:
        fr["w2c"] = fr["w2c"].clone()
        fr["w2c"][:3, 3] *= norm_scale
    return frames, colmap_model, norm_scale


def initial_colors(colors: Iterable[Any]) -> list[list[float]]:
    """Point colours from 0 to 1, with grey for the points COLMAP left uncoloured at (0, 0, 0).

    gsplat clamps colours at black, where the gradient is zero, so a black splat never changes.
    """
    return [[c / 255.0 for c in color] if any(color) else [0.5, 0.5, 0.5] for color in colors]


def split_train_eval_frames(
    frames: list[dict[str, Any]], eval_split_every: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hold out every `eval_split_every`-th sorted frame, or none if too few would be left to train."""
    if eval_split_every <= 0:
        return frames, []
    train_idx, eval_idx = split_holdout_indices(len(frames), holdout_stride=eval_split_every)
    if not eval_idx or len(train_idx) < MIN_TRAIN_FRAMES_WITH_HOLDOUT:
        return frames, []
    return [frames[i] for i in train_idx], [frames[i] for i in eval_idx]


def shuffled_forever(frames: list[dict[str, Any]], rng: random.Random) -> Iterator[dict[str, Any]]:
    """Every frame once in random order, then again in another order."""
    order = list(range(len(frames)))
    while True:
        rng.shuffle(order)
        yield from (frames[i] for i in order)


def photos_ahead(frames: Iterator[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], Any]]:
    """Read the next photos on other threads. One 4K JPEG can take longer to read than a step to train."""
    workers = min(8, os.cpu_count() or 1)
    waiting: deque[tuple[dict[str, Any], Any]] = deque()
    with ThreadPoolExecutor(workers) as pool:
        for frame in frames:
            waiting.append((frame, pool.submit(load_frame_array, frame["path"], frame["w"], frame["h"])))
            if len(waiting) > 2 * workers:
                ready, photo = waiting.popleft()
                yield ready, photo.result()
        for ready, photo in waiting:
            yield ready, photo.result()


def prune_preview_plys(output_dir: Path, keep: int = PREVIEW_PLYS_TO_KEEP) -> None:
    """Delete all but the most recently written previews; a client may still be reading the last one."""
    previews: list[tuple[int, str, Path]] = []
    for path in output_dir.glob("preview_step_*.ply"):
        try:
            info = path.lstat()
        except OSError:
            continue  # Removed by someone else since the listing.
        if stat.S_ISREG(info.st_mode):
            previews.append((info.st_mtime_ns, path.name, path))
    for _, _, stale in sorted(previews)[:-keep]:
        stale.unlink(missing_ok=True)


def stop_if_collapsed(scores: list[float], done: int, iters: int) -> None:
    """Raise once the average of the last scores is far below the best such average."""
    n = COLLAPSE_SCORES
    means = [sum(scores[i - n : i]) / n for i in range(n, len(scores) + 1)]
    if means and max(means) - means[-1] > COLLAPSE_DROP_DB:
        raise RuntimeError(
            f"Stopped at step {done} of {iters} because the splat was falling apart. Its picture score "
            f"dropped from {max(means):.1f} to {means[-1]:.1f} dB, and going on would waste the rest of the run"
        )


def _psnr(render: Any, target: Any) -> float:
    mse = float(((render.detach().clamp(0, 1) - target) ** 2).mean())
    return round(-10.0 * math.log10(max(mse, 1e-8)), 2)


def _render_frame(
    params: Any, frame: dict[str, Any], *, sh_degree: int, rasterize_mode: str
) -> tuple[Any, dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization

    renders, _, info = rasterization(
        means=params["means"],
        quats=F.normalize(params["quats"], dim=-1),
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=make_gsplat_colors(params),
        viewmats=frame["w2c"][None],
        Ks=frame["K"][None],
        width=frame["w"],
        height=frame["h"],
        sh_degree=sh_degree,
        packed=True,
        rasterize_mode=rasterize_mode,
    )
    return renders, info


def _mean_holdout_psnr(
    params: Any,
    eval_frames: list[dict[str, Any]],
    *,
    sh_degree: int,
    rasterize_mode: str,
    device: str,
) -> float:
    import torch

    scores = []
    with torch.no_grad():
        for frame in eval_frames:
            target = load_frame_tensor_cuda(frame["path"], frame["w"], frame["h"], device=device)
            renders = _render_frame(
                params, frame, sh_degree=sh_degree, rasterize_mode=rasterize_mode
            )[0]
            scores.append(_psnr(renders[0], target[0]))
            del target, renders  # Otherwise they overlap the next frame's allocation.
    return round(sum(scores) / len(scores), 2)


def _splat_tensors_are_consistent(params: Any, optimizers: dict[str, Any]) -> bool:
    """True when an interrupted densification left every parameter with complete, matching Adam state."""
    count = params["means"].shape[0]
    if set(params.keys()) != set(optimizers):
        return False
    for name, optimizer in optimizers.items():
        param = params[name]
        owned = [p for group in optimizer.param_groups for p in group["params"]]
        if param.shape[0] != count or len(owned) != 1 or owned[0] is not param:
            return False
        state = optimizer.state.get(param) or {}
        if "step" not in state:
            return False
        for moment in ("exp_avg", "exp_avg_sq"):
            if moment not in state or tuple(state[moment].shape) != tuple(param.shape):
                return False
    return True


def _export_full_ply(params: Any, norm_scale: float, path: Path) -> None:
    """Export every splat with SH3, falling back to host memory if the GPU copy does not fit."""
    import torch
    import torch.nn.functional as F
    from gsplat import export_splats

    def _export(tensors: dict[str, Any]) -> None:
        export_splats(
            tensors["means"] / norm_scale,
            tensors["scales"] - math.log(norm_scale),
            F.normalize(tensors["quats"], dim=-1),
            tensors["opacities"],
            tensors["sh0"],
            tensors["shN"],
            format="ply",
            save_to=str(path),
        )

    torch.cuda.empty_cache()
    try:
        with torch.no_grad():
            out_of_memory = False
            try:
                _export({name: params[name].detach() for name in params})
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True
            # Retry outside `except`: the live traceback would keep the failed GPU tensors allocated.
            if out_of_memory:
                torch.cuda.empty_cache()
                _export({name: params[name].detach().cpu() for name in params})
    except BaseException:
        path.unlink(missing_ok=True)  # A truncated PLY must not pass for a result.
        raise


def run_gsplat_training(
    *,
    sparse_dir: Path,
    images_dir: Path,
    undistort_dir: Path,
    output_dir: Path,
    final_ply_name: str,
    iterations: int,
    max_splats: int,
    preview_interval: int,
    preview_max_splats: int,
    render_interval: int,
    max_resolution: int = 0,
    render_mode: str = "default",
    device: str = "cuda",
    cancel_ev: threading.Event | None = None,
    on_undistort_progress: Callable[[str], None] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_preview_render: Callable[[Path, int, str, float], None] | None = None,
    on_preview_splat: Callable[[Path, int], None] | None = None,
    eval_split_every: int = 0,
    eval_interval: int = DEFAULT_EVAL_INTERVAL_STEPS,
    checkpoint_interval: int = 0,
    on_checkpoint: Callable[[Path, int, dict[str, Any]], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run unified gsplat MCMC training with pinhole undistortion, maxResolution, and disk streaming.

    Isolated non-finite losses and CUDA OOMs skip a step instead of ending an unattended run.
    """
    import numpy as np
    import pycolmap
    import torch
    import torch.nn.functional as F
    from gsplat import MCMCStrategy
    from PIL import Image
    from pytorch_msssim import ssim

    iters = int(iterations)
    cap = int(max_splats)
    max_res = int(max_resolution or 0)
    rasterize_mode = (
        "antialiased" if str(render_mode or "default").strip().lower() == "mip" else "classic"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    def _warn(detail: str) -> None:
        if callable(on_warning):
            on_warning(detail)

    frames, model, norm_scale = prepare_training_frames(
        pycolmap=pycolmap,
        sparse_dir=sparse_dir,
        images_dir=images_dir,
        undistort_dir=undistort_dir,
        max_res=max_res,
        device=device,
        on_undistort_progress=on_undistort_progress,
    )

    pts_xyz = np.array([p.xyz for p in model.points3D.values()], dtype=np.float32) * norm_scale
    pts_rgb = np.array(initial_colors(p.color for p in model.points3D.values()), dtype=np.float32)
    n_pts = pts_xyz.shape[0]
    init_scales = compute_knn_initial_scales(pts_xyz, init_scale=0.1, k=3)

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(pts_xyz).to(device)),
            "scales": torch.nn.Parameter(torch.from_numpy(init_scales).to(device)),
            "quats": torch.nn.Parameter(
                torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(n_pts, 1)
            ),
            "opacities": torch.nn.Parameter(torch.zeros((n_pts,), device=device)),
            "sh0": torch.nn.Parameter(torch.from_numpy((pts_rgb - 0.5) / SH_C0).unsqueeze(1).to(device)),
            "shN": torch.nn.Parameter(torch.zeros((n_pts, 15, 3), device=device)),
        }
    )
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=MEANS_LR),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3),
        "shN": torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0),
    }
    means_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1.0 / max(1, iters))
    )
    refine_stop_iter = min(25_000, max(500, int(iters * 0.83))) if iters > 600 else iters
    strategy = MCMCStrategy(cap_max=cap, refine_start_iter=500, refine_stop_iter=refine_stop_iter)
    state = strategy.initialize_state()
    rng = random.Random(42)
    train_frames, eval_frames = split_train_eval_frames(frames, int(eval_split_every or 0))
    if int(eval_split_every or 0) > 0 and not eval_frames:
        _warn(f"Too few frames ({len(frames)}) to hold any out for evaluation; training on all of them")
    photos = photos_ahead(islice(shuffled_forever(train_frames, rng), iters))
    non_finite_streak = 0
    oom_streak = 0
    scores: list[float] = []
    train_psnr: float | None = None
    eval_psnr: float | None = None
    last_eval_step = 0
    done = 0
    t0 = time.monotonic()

    def _zero_grads() -> None:
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)

    def _step_optimizers() -> None:
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_scheduler.step()

    def _evaluate(completed_steps: int) -> None:
        nonlocal eval_psnr, last_eval_step
        last_eval_step = completed_steps
        eval_psnr = None  # A failed evaluation must not report the previous score as current.
        out_of_memory = False
        try:
            score = _mean_holdout_psnr(
                params,
                eval_frames,
                sh_degree=min(3, max(0, completed_steps - 1) // 1000),
                rasterize_mode=rasterize_mode,
                device=device,
            )
        except torch.cuda.OutOfMemoryError:
            out_of_memory = True
        if out_of_memory:
            torch.cuda.empty_cache()
            _warn(f"CUDA out of memory during held-out evaluation at step {completed_steps}; skipped it")
        elif math.isfinite(score):
            eval_psnr = score
        else:
            _warn(f"Held-out evaluation at step {completed_steps} was not a finite number; skipped it")

    for step in range(iters):
        if cancel_ev is not None and cancel_ev.is_set():
            return {"cancelled": True, "step": step}

        fr, photo = next(photos)
        sh_deg = min(3, step // 1000)
        gt = renders = info = l1 = ssim_loss = opacity_reg = scale_reg = loss = None
        out_of_memory = False
        phase = "forward"
        try:
            gt = frame_tensor(photo, device=device)
            renders, info = _render_frame(
                params, fr, sh_degree=sh_deg, rasterize_mode=rasterize_mode
            )
            strategy.step_pre_backward(params, optimizers, state, step, info)
            l1 = F.l1_loss(renders, gt)
            ssim_loss = 1.0 - ssim(
                renders.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0
            )
            opacity_reg = 0.01 * torch.abs(torch.sigmoid(params["opacities"])).mean()
            scale_reg = 0.01 * torch.abs(torch.exp(params["scales"])).mean()
            loss = 0.8 * l1 + 0.2 * ssim_loss + opacity_reg + scale_reg
            finite = bool(torch.isfinite(loss))
            if finite:
                loss.backward()
                phase = "optimizer"
                _step_optimizers()
                phase = "strategy"
                strategy.step_post_backward(
                    params,
                    optimizers,
                    state,
                    step,
                    info,
                    lr=float(means_scheduler.get_last_lr()[0]),
                )
        except torch.cuda.OutOfMemoryError:
            out_of_memory = True

        # Recover outside `except`: the live traceback would keep the failed GPU tensors allocated.
        if out_of_memory:
            gt = renders = info = l1 = ssim_loss = opacity_reg = scale_reg = loss = None
            _zero_grads()
            torch.cuda.empty_cache()
            oom_streak += 1
            # An interrupted update can leave tensors of different sizes. Training can't go on with
            # those, but the splats they all still hold can be saved.
            intact = phase == "forward" or _splat_tensors_are_consistent(params, optimizers)
            if not intact or oom_streak > MAX_CONSECUTIVE_OOMS:
                if done == 0:
                    raise RuntimeError(
                        "CUDA out of memory before the first step finished; lower maxSplats or maxResolution"
                    )
                _warn(
                    f"The GPU ran out of memory at step {step + 1} of {iters}, so training stopped early. "
                    "The splat was saved as it was. Next time, use fewer splats or smaller photos"
                )
                if not intact:
                    count = min(params[name].shape[0] for name in params)
                    params = {name: params[name].detach()[:count] for name in params}
                break
            strategy.refine_stop_iter = min(strategy.refine_stop_iter, step)
            _warn(
                f"CUDA out of memory at step {step + 1}; stopped adding splats at "
                f"{int(params['means'].shape[0])} and continuing"
            )
            continue
        if not finite:
            gt = renders = info = l1 = ssim_loss = opacity_reg = scale_reg = loss = None
            _zero_grads()
            non_finite_streak += 1
            if non_finite_streak > MAX_CONSECUTIVE_NON_FINITE_LOSSES:
                raise RuntimeError(
                    f"Training diverged: the loss was NaN or infinite on {non_finite_streak} "
                    f"consecutive steps (step {step + 1})"
                )
            _warn(f"Skipped step {step + 1}: the loss was NaN or infinite")
            continue
        oom_streak = 0
        non_finite_streak = 0

        done = step + 1
        evaluated = bool(eval_frames) and (done % max(1, eval_interval) == 0 or done == iters)
        if evaluated:
            _evaluate(done)

        if callable(on_progress) and (step % 250 == 0 or done == iters or evaluated):
            elapsed = max(0.01, time.monotonic() - t0)
            train_psnr = _psnr(renders[0], gt[0])
            progress = {
                "currentStep": done,
                "totalSteps": iters,
                "activeSplatCount": int(params["means"].shape[0]),
                "maxSplatCount": cap,
                "stepsPerSecond": round(done / elapsed, 2),
                "elapsedSeconds": round(elapsed, 1),
                "loss": round(float(loss.detach()), 4),
                "psnr": train_psnr,
            }
            if eval_psnr is not None:
                progress["evalPsnr"] = eval_psnr
            on_progress(progress)
            scores.append(train_psnr)
            stop_if_collapsed(scores, done, iters)

        if callable(on_preview_render) and (done % render_interval == 0 or done == iters):
            img_out = renders[0].detach().clamp(0, 1)
            render_path = output_dir / f"render_step_{done:06d}.jpg"
            pil_out = Image.fromarray((img_out * 255.0).to(torch.uint8).cpu().numpy())
            pil_out.thumbnail((960, 960))
            pil_out.save(render_path, quality=85)
            on_preview_render(render_path, done, fr["name"], _psnr(renders[0], gt[0]))
            del img_out

        if callable(on_preview_splat) and done % preview_interval == 0 and done < iters:
            prev_path = output_dir / f"preview_step_{done:06d}.ply"
            export_compact_gsplat_preview_ply(
                prev_path,
                means=params["means"] / norm_scale,
                scales=params["scales"] - math.log(norm_scale),
                quats=params["quats"],
                opacities=params["opacities"],
                sh0=params["sh0"],
                max_splats=preview_max_splats,
            )
            on_preview_splat(prev_path, done)
            try:
                prune_preview_plys(output_dir)
            except Exception as exc:
                _warn(f"Could not delete old preview files: {exc}")

        checkpoint_due = (
            callable(on_checkpoint)
            and checkpoint_interval > 0
            and done % checkpoint_interval == 0
            and done < iters
        )
        if checkpoint_due:
            train_psnr = _psnr(renders[0], gt[0])
            metrics = {
                "totalSteps": iters,
                "splatCount": int(params["means"].shape[0]),
                "loss": round(float(loss.detach()), 4),
                "psnr": train_psnr,
                "evalPsnr": eval_psnr,
            }

        del renders, gt, info, loss, l1, ssim_loss, opacity_reg, scale_reg

        if checkpoint_due:
            ckpt_path = output_dir / f"checkpoint_step_{done:06d}.ply"
            try:
                _export_full_ply(params, norm_scale, ckpt_path)
                on_checkpoint(ckpt_path, done, metrics)
            except Exception as exc:
                ckpt_path.unlink(missing_ok=True)
                _warn(f"Could not write the step {done} checkpoint: {exc}")
            torch.cuda.empty_cache()

    if eval_frames and last_eval_step < done:
        _evaluate(done)

    # Adam keeps two extra copies of every splat; release them before the full-size export.
    _zero_grads()
    optimizers.clear()
    del means_scheduler
    final_ply = output_dir / final_ply_name
    _export_full_ply(params, norm_scale, final_ply)
    return {
        "cancelled": False,
        "iterations": done,
        "splatCount": int(params["means"].shape[0]),
        "finalPly": final_ply,
        "frameCount": len(frames),
        "evalFrameCount": len(eval_frames),
        "psnr": train_psnr,
        "evalPsnr": eval_psnr,
    }
