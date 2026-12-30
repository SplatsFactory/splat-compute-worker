"""Train repaired pictures into a separate, removable layer.

The captured splat is never changed. A layer is two things: new splats, and one number per captured
splat saying how visible it stays (1 = untouched, 0 = hidden). Drop both and the capture is back.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

from .distill import load_frame_tensor_cuda, make_gsplat_colors, scaled_refine_dims


def merge_layer(base: dict[str, Any], layer: dict[str, Any], visibility: Any) -> dict[str, Any]:
    """The captured splat with its layer on, as one ordinary set of splat parameters."""
    import torch

    seen = (torch.sigmoid(base["opacities"]) * visibility.to(base["opacities"])).clamp(1e-6, 1 - 1e-6)
    shown = {**base, "opacities": torch.logit(seen)}
    return {k: torch.cat([shown[k], layer[k].to(shown[k])]) for k in base}


def brushed_mask(balls: Any, w2c: Any, k: Any, depth: Any, alpha: Any) -> tuple[Any, Any, Any]:
    """Where a camera sees the brushed balls: (mask, depth of the nearest ball, how far back it reaches).

    A pixel counts when a ball covers it and the capture has nothing in front of that ball there.
    """
    import torch

    h, w = depth.shape
    mask, near, far = torch.zeros_like(depth, dtype=torch.bool), torch.full_like(depth, torch.inf), torch.zeros_like(depth)
    y, x = torch.meshgrid(torch.arange(h, device=depth.device) + 0.5, torch.arange(w, device=depth.device) + 0.5, indexing="ij")
    at = balls[:, :3] @ w2c[:3, :3].T + w2c[:3, 3]
    for (cx, cy, z), size in zip(at.tolist(), balls[:, 3].tolist()):
        if z <= size:
            continue
        reach = size / z * float(k[0, 0])
        u, v = cx / z * float(k[0, 0]) + float(k[0, 2]), cy / z * float(k[1, 1]) + float(k[1, 2])
        if u + reach < 0 or v + reach < 0 or u - reach > w or v - reach > h:
            continue
        rows, columns = slice(max(0, int(v - reach)), int(v + reach) + 2), slice(max(0, int(u - reach)), int(u + reach) + 2)
        hit = (x[rows, columns] - u) ** 2 + (y[rows, columns] - v) ** 2 <= reach**2
        hit &= (depth[rows, columns] > z - size) | (alpha[rows, columns] < 0.5)
        mask[rows, columns] |= hit
        near[rows, columns] = torch.where(hit, near[rows, columns].clamp(max=z), near[rows, columns])
        far[rows, columns] = torch.where(hit, far[rows, columns].clamp(min=z + 2 * size), far[rows, columns])
    return mask, near, far


def cuda_train_repair_layer(
    *,
    base: dict[str, Any],
    sh_degree: int,
    real_frames: Sequence[dict[str, Any]],
    repaired: Sequence[dict[str, Any]],
    steps: int = 3000,
    seed_splats: int = 200_000,
    max_splats: int = 400_000,
    real_share: float = 0.5,
    region: Sequence[dict[str, Any]] = (),
    max_res: int = 0,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_ev: Any = None,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Returns (layer splats, visibility per captured splat, summary), all on the CPU.

    `repaired` items are cameras with `enhancedPath`. With a `region` (balls in splat coordinates) only what
    those balls cover is repaired: everywhere else the target is the capture itself.
    """
    import torch
    import torch.nn.functional as F
    from gsplat import MCMCStrategy, rasterization
    from pytorch_msssim import ssim

    fixed = {k: v.to("cuda") for k, v in base.items()}
    fixed_quats = F.normalize(fixed["quats"], dim=-1)
    fixed_scales, fixed_seen, fixed_colors = fixed["scales"].exp(), fixed["opacities"].sigmoid(), make_gsplat_colors(fixed)

    def camera(item: dict[str, Any]) -> tuple[Any, Any, int, int]:
        w, h, s = scaled_refine_dims(item["width"], item["height"], max_res)
        k = torch.tensor([[item["fx"] * s, 0, item["cx"] * s], [0, item["fy"] * s, item["cy"] * s], [0, 0, 1]], dtype=torch.float32, device="cuda")
        return torch.tensor(item["worldToCamera"], dtype=torch.float32, device="cuda"), k, w, h

    def draw(cam: tuple[Any, Any, int, int], seen: Any, layer: Any = None, mode: str = "RGB") -> tuple[Any, Any, Any]:
        parts = [fixed["means"], fixed_quats, fixed_scales, seen, fixed_colors]
        if layer is not None:
            new = [layer["means"], F.normalize(layer["quats"], dim=-1), layer["scales"].exp(), layer["opacities"].sigmoid(), make_gsplat_colors(layer)]
            parts = [torch.cat(p) for p in zip(parts, new)]
        w2c, k, w, h = cam
        return rasterization(*parts, viewmats=w2c[None], Ks=k[None], width=w, height=h, sh_degree=sh_degree, packed=True, render_mode=mode)

    # Start new splats where the repair differs from the capture, at the depth the capture has there.
    balls = torch.tensor([[*b["center"], b["radius"]] for b in region], device="cuda").reshape(-1, 4)
    views, seeds, touched = [], [], torch.zeros(len(fixed["means"]), dtype=torch.bool, device="cuda")
    for ball in balls:
        touched |= (fixed["means"] - ball[:3]).norm(dim=1) < 1.25 * ball[3]
    per_view = max(1, seed_splats // max(1, len(repaired)))
    for item in repaired:
        w2c, k, w, h = cam = camera(item)
        with torch.no_grad():
            shot, alpha, _ = draw(cam, fixed_seen, mode="RGB+ED")
        now, depth, alpha = shot[0, ..., :3].clamp(0, 1), shot[0, ..., 3], alpha[0, ..., 0]
        goal = load_frame_tensor_cuda(item["enhancedPath"], w, h)[0]
        inside, far = torch.ones_like(depth, dtype=torch.bool), torch.full_like(depth, torch.inf)
        if region:
            inside, near, far = brushed_mask(balls, w2c, k, depth, alpha)
            depth = torch.where(inside & (alpha < 0.5), near, depth)
            soft = F.avg_pool2d(inside[None, None].float(), 17, 1, 8, count_include_pad=False)[0, 0, ..., None]
            goal = goal * soft + now * (1 - soft)
        views.append((cam, goal[None]))
        weight = F.avg_pool2d((goal - now).abs().mean(-1)[None, None], 9, 1, 4)[0, 0] * inside * (depth > 0)
        if weight.sum() <= 0:
            continue
        count = min(per_view, int(inside.sum()) + 1)  # A small area needs only a few.
        pick = torch.multinomial(weight.flatten(), count, replacement=True)
        y, x = (pick // w).float() + torch.rand(count, device="cuda"), (pick % w).float() + torch.rand(count, device="cuda")
        z = depth.flatten()[pick]
        at = torch.stack([(x - k[0, 2]) / k[0, 0] * z, (y - k[1, 2]) / k[1, 1] * z, z], -1)
        spread = math.sqrt(float((weight > weight.mean()).sum()) / count)
        seeds.append((((at - w2c[:3, 3]) @ w2c[:3, :3]), goal.reshape(-1, 3)[pick], z / k[0, 0] * max(1.0, spread)))
        # Captured splats in the repaired area may be hidden. With a region that is judged where it was brushed.
        if region and not item.get("isBrushed"):
            continue
        p = fixed["means"] @ w2c[:3, :3].T + w2c[:3, 3]
        px, py = (p[:, 0] / p[:, 2] * k[0, 0] + k[0, 2]).long(), (p[:, 1] / p[:, 2] * k[1, 1] + k[1, 2]).long()
        shown = ((p[:, 2] > 0) & (px >= 0) & (px < w) & (py >= 0) & (py < h)).nonzero()[:, 0]
        touched[shown[inside[py[shown], px[shown]] & (p[shown, 2] < far[py[shown], px[shown]])]] = True
    if not seeds:
        raise ValueError("The repaired pictures match the splat already, so there is nothing to add.")

    at, color, size = (torch.cat(s) for s in zip(*seeds))
    n = len(at)
    layer = torch.nn.ParameterDict(
        {
            "means": at,
            "scales": size.log()[:, None].repeat(1, 3),
            "quats": torch.tensor([[1.0, 0, 0, 0]], device="cuda").repeat(n, 1),
            "opacities": torch.full((n,), 0.0, device="cuda"),
            "sh0": ((color - 0.5) / 0.28209479177387814).reshape(n, *fixed["sh0"].shape[1:]),
            "shN": torch.zeros(n, *fixed["shN"].shape[1:], device="cuda"),
        }
    )
    index = touched.nonzero()[:, 0]
    keep = torch.nn.Parameter(torch.full((len(index),), 5.0, device="cuda"))
    centers = torch.stack([-camera(f)[0][:3, :3].T @ camera(f)[0][:3, 3] for f in real_frames])
    extent = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
    rates = {"means": 1.6e-4 * extent, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 0.0}
    optimizers = {k: torch.optim.Adam([layer[k]], lr=r, eps=1e-15) for k, r in rates.items()}
    keep_optimizer = torch.optim.Adam([keep], lr=5e-2)
    slow_down = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1 / steps))
    strategy = MCMCStrategy(cap_max=min(max_splats, 2 * n), refine_start_iter=min(200, steps // 5), refine_stop_iter=int(steps * 0.8))
    state = strategy.initialize_state()

    def seen_now() -> Any:
        return fixed_seen.index_copy(0, index, fixed_seen[index] * keep.sigmoid())

    order: dict[bool, list[int]] = {True: [], False: []}
    done, loss_value, started = 0, 0.0, time.monotonic()
    for step in range(steps):
        if cancel_ev is not None and cancel_ev.is_set():
            break
        real = bool(real_frames) and float(torch.rand(())) < real_share
        pool = real_frames if real else views
        order[real] = order[real] or torch.randperm(len(pool)).tolist()
        item = pool[order[real].pop()]
        cam, goal = (camera(item), None) if real else item
        goal = load_frame_tensor_cuda(item["path"], cam[2], cam[3]) if real else goal
        image, _, info = draw(cam, seen_now(), layer)
        loss = 0.8 * F.l1_loss(image, goal) + 0.2 * (1 - ssim(image.permute(0, 3, 1, 2), goal.permute(0, 3, 1, 2), data_range=1.0))
        loss = loss + 0.01 * layer["opacities"].sigmoid().mean() + 0.01 * layer["scales"].exp().mean() + 0.01 * (1 - keep.sigmoid()).sum() / len(fixed_seen)
        loss.backward()
        for opt in (*optimizers.values(), keep_optimizer):
            opt.step()
            opt.zero_grad(set_to_none=True)
        slow_down.step()
        strategy.step_post_backward(layer, optimizers, state, step, info, lr=slow_down.get_last_lr()[0])
        done += 1
        if on_progress and (done % 100 == 0 or done == steps):
            loss_value = float(loss)
            on_progress({"currentStep": done, "totalSteps": steps, "activeSplatCount": len(layer["means"]), "loss": round(loss_value, 4), "stepsPerSecond": round(done / (time.monotonic() - started), 2)})

    visibility = torch.ones(len(fixed_seen))
    visibility[index.cpu()] = keep.detach().sigmoid().cpu()
    visibility[visibility > 0.98] = 1.0
    summary = {"steps": done, "newSplats": len(layer["means"]), "hiddenSplats": int((visibility < 0.5).sum()), "loss": loss_value}
    return {k: v.detach().cpu() for k, v in layer.items()}, visibility, summary
