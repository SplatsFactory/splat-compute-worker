"""CUDA/gsplat MCMC training loop with pinhole undistortion, maxResolution scaling, and on-demand disk streaming."""

from __future__ import annotations

import math
import random
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import numpy as np

from ..reconstruct.undistort import camera_intrinsics, safe_image_path, undistort_colmap_to_pinhole
from ..refine.distill import load_frame_tensor_cuda, make_gsplat_colors, scaled_refine_dims
from .preview_ply import SH_C0, export_compact_gsplat_preview_ply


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
) -> tuple[list[dict[str, Any]], Any, float, float]:
    """Undistort cameras to PINHOLE, read header-only dimensions, apply maxResolution, and normalize poses.

    Returns `(frames, colmap_model, norm_scale, scene_scale)`. Each frame holds ONLY lightweight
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
    scaled_centers = centers * norm_scale
    scene_scale = float((scaled_centers - scaled_centers.mean(0)).norm(dim=1).max()) * 1.1
    return frames, colmap_model, norm_scale, scene_scale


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
) -> dict[str, Any]:
    """Run unified gsplat MCMC training with pinhole undistortion, maxResolution, and disk streaming."""
    import numpy as np
    import pycolmap
    import torch
    import torch.nn.functional as F
    from gsplat import MCMCStrategy, export_splats, rasterization
    from PIL import Image
    from pytorch_msssim import ssim

    iters = int(iterations)
    cap = int(max_splats)
    max_res = int(max_resolution or 0)
    rasterize_mode = (
        "antialiased" if str(render_mode or "default").strip().lower() == "mip" else "classic"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frames, model, norm_scale, scene_scale = prepare_training_frames(
        pycolmap=pycolmap,
        sparse_dir=sparse_dir,
        images_dir=images_dir,
        undistort_dir=undistort_dir,
        max_res=max_res,
        device=device,
        on_undistort_progress=on_undistort_progress,
    )

    pts_xyz = np.array([p.xyz for p in model.points3D.values()], dtype=np.float32) * norm_scale
    pts_rgb = np.array([p.color for p in model.points3D.values()], dtype=np.float32) / 255.0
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
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale),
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
    n_frames = len(frames)
    frame_order = list(range(n_frames))
    rng.shuffle(frame_order)
    epoch_cursor = 0
    t0 = time.monotonic()

    for step in range(iters):
        if cancel_ev is not None and cancel_ev.is_set():
            return {"cancelled": True, "step": step}

        if epoch_cursor >= n_frames:
            rng.shuffle(frame_order)
            epoch_cursor = 0
        fr = frames[frame_order[epoch_cursor]]
        epoch_cursor += 1
        gt = load_frame_tensor_cuda(fr["path"], fr["w"], fr["h"], device=device)
        sh_deg = min(3, step // 1000)
        renders, _, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=make_gsplat_colors(params),
            viewmats=fr["w2c"][None],
            Ks=fr["K"][None],
            width=fr["w"],
            height=fr["h"],
            sh_degree=sh_deg,
            packed=True,
            rasterize_mode=rasterize_mode,
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)
        l1 = F.l1_loss(renders, gt)
        ssim_loss = 1.0 - ssim(renders.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0)
        opacity_reg = 0.01 * torch.abs(torch.sigmoid(params["opacities"])).mean()
        scale_reg = 0.01 * torch.abs(torch.exp(params["scales"])).mean()
        loss = 0.8 * l1 + 0.2 * ssim_loss + opacity_reg + scale_reg
        loss.backward()
        for name, opt in optimizers.items():
            opt.step()
            opt.zero_grad(set_to_none=True)
            if name == "means":
                means_scheduler.step()
        strategy.step_post_backward(
            params,
            optimizers,
            state,
            step,
            info,
            lr=float(means_scheduler.get_last_lr()[0]),
        )

        if callable(on_progress) and (step % 250 == 0 or step == iters - 1):
            elapsed = max(0.01, time.monotonic() - t0)
            mse = float(((renders[0].detach().clamp(0, 1) - gt[0]) ** 2).mean())
            psnr = round(-10.0 * math.log10(max(mse, 1e-8)), 2)
            on_progress(
                {
                    "currentStep": step + 1,
                    "totalSteps": iters,
                    "activeSplatCount": int(params["means"].shape[0]),
                    "maxSplatCount": cap,
                    "stepsPerSecond": round((step + 1) / elapsed, 2),
                    "elapsedSeconds": round(elapsed, 1),
                    "loss": round(float(loss), 4),
                    "psnr": psnr,
                }
            )

        if callable(on_preview_render) and (
            ((step + 1) % render_interval == 0 and (step + 1) < iters) or step == iters - 1
        ):
            img_out = renders[0].detach().clamp(0, 1)
            mse_r = float(((img_out - gt[0]) ** 2).mean())
            psnr_r = round(-10.0 * math.log10(max(mse_r, 1e-8)), 2)
            render_path = output_dir / f"render_step_{step + 1:06d}.jpg"
            pil_out = Image.fromarray((img_out * 255.0).to(torch.uint8).cpu().numpy())
            pil_out.thumbnail((960, 960))
            pil_out.save(render_path, quality=85)
            on_preview_render(render_path, step + 1, fr["name"], psnr_r)

        if callable(on_preview_splat) and (step + 1) % preview_interval == 0 and (step + 1) < iters:
            prev_path = output_dir / f"preview_step_{step + 1:06d}.ply"
            export_compact_gsplat_preview_ply(
                prev_path,
                means=params["means"] / norm_scale,
                scales=params["scales"] - math.log(norm_scale),
                quats=params["quats"],
                opacities=params["opacities"],
                sh0=params["sh0"],
                max_splats=preview_max_splats,
            )
            on_preview_splat(prev_path, step + 1)

        del renders, gt, info, loss, l1, ssim_loss, opacity_reg, scale_reg

    final_ply = output_dir / final_ply_name
    export_splats(
        params["means"].detach() / norm_scale,
        params["scales"].detach() - math.log(norm_scale),
        F.normalize(params["quats"].detach(), dim=-1),
        params["opacities"].detach(),
        params["sh0"].detach(),
        params["shN"].detach(),
        format="ply",
        save_to=str(final_ply),
    )
    return {
        "cancelled": False,
        "iterations": iters,
        "splatCount": int(params["means"].shape[0]),
        "finalPly": final_ply,
        "frameCount": len(frames),
    }
