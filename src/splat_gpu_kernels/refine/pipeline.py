"""Sequential 24 GB VRAM-safe refine orchestrator, OOM backoff, and holdout eval reconciliation."""

from __future__ import annotations

import gc
from typing import Any, Callable, Sequence


def clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def reset_cuda_peak_memory_stats() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def get_cuda_vram_stats() -> dict[str, int]:
    """Return current & peak CUDA memory_allocated() / memory_reserved() bytes."""
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "allocatedBytes": int(torch.cuda.memory_allocated()),
                "peakAllocatedBytes": int(torch.cuda.max_memory_allocated()),
                "reservedBytes": int(torch.cuda.memory_reserved()),
            }
    except Exception:
        pass
    return {"allocatedBytes": 0, "peakAllocatedBytes": 0, "reservedBytes": 0}


def is_oom_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def run_with_oom_resolution_backoff(
    fn: Callable[[int], Any],
    *,
    initial_resolution: int,
    min_resolution: int = 512,
    on_backoff: Callable[[int, int], None] | None = None,
    fallback_fn: Callable[[int], Any] | None = None,
    on_fallback: Callable[[int], None] | None = None,
    clear_cache: Callable[[], None] = clear_cuda_cache,
) -> tuple[Any, int]:
    """Run a GPU step, halving working resolution down to `min_resolution` on OOM,
    then optionally attempting a smaller-active-region / chunked-camera fallback before failing cleanly.

    CRITICAL: Exits the `try/except` block completely (clearing the exception & traceback) BEFORE
    calling `clear_cache()` and BEFORE retrying or calling `fallback_fn`.
    """
    res = max(min_resolution, int(initial_resolution))
    while True:
        oom_hit = False
        oom_msg = ""
        try:
            return fn(res), res
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            oom_hit = True
            oom_msg = str(exc)
            exc.__traceback__ = None
            del exc

        if oom_hit:
            clear_cache()
            next_res = max(min_resolution, res // 2)
            if next_res < res:
                if on_backoff is not None:
                    on_backoff(res, next_res)
                res = next_res
                continue

            if fallback_fn is None:
                raise RuntimeError(
                    f"CUDA out of memory even at minimum resolution {res}px; "
                    f"aborting cleanly without truncating parent splats ({oom_msg})"
                )

            if on_fallback is not None:
                on_fallback(res)

            fb_oom_hit = False
            fb_oom_msg = ""
            try:
                return fallback_fn(res), res
            except Exception as fb_exc:
                if not is_oom_error(fb_exc):
                    raise
                fb_oom_hit = True
                fb_oom_msg = str(fb_exc)
                fb_exc.__traceback__ = None
                del fb_exc

            if fb_oom_hit:
                clear_cache()
                raise RuntimeError(
                    f"CUDA out of memory even at minimum resolution {res}px and "
                    "smaller-active-region/chunked-camera fallback; "
                    f"aborting cleanly without truncating parent splats ({fb_oom_msg})"
                )


def reconcile_matched_holdout_eval(
    *,
    baseline_psnr: float | None,
    baseline_config: tuple[int, bool],
    eval_post: Callable[[int, bool], tuple[float | None, tuple[int, bool]]],
    eval_baseline_at: Callable[[int, bool], tuple[float | None, tuple[int, bool]]],
    on_reeval_baseline: Callable[[tuple[int, bool], tuple[int, bool]], None] | None = None,
) -> tuple[float | None, float | None, tuple[int, bool]]:
    """Run post-refine holdout evaluation and guarantee apples-to-apples baseline comparison."""
    refined_psnr, post_cfg = eval_post(baseline_config[0], baseline_config[1])
    if refined_psnr is None or baseline_psnr is None:
        return baseline_psnr, refined_psnr, post_cfg

    matched_base_cfg = baseline_config
    for _ in range(3):
        if post_cfg == matched_base_cfg:
            return baseline_psnr, refined_psnr, post_cfg
        if on_reeval_baseline is not None:
            on_reeval_baseline(matched_base_cfg, post_cfg)
        baseline_psnr, matched_base_cfg = eval_baseline_at(post_cfg[0], post_cfg[1])
        if baseline_psnr is None:
            return None, refined_psnr, post_cfg
        if matched_base_cfg == post_cfg:
            return baseline_psnr, refined_psnr, post_cfg
        refined_psnr, post_cfg = eval_post(matched_base_cfg[0], matched_base_cfg[1])
        if refined_psnr is None:
            return baseline_psnr, None, post_cfg

    if matched_base_cfg != post_cfg:
        return None, None, post_cfg
    return baseline_psnr, refined_psnr, post_cfg


def execute_sequential_refine_rounds(
    *,
    rounds_candidates: Sequence[Sequence[dict[str, Any]]],
    render_phase: Callable[[int, Sequence[dict[str, Any]]], list[dict[str, Any]]],
    enhance_phase: Callable[[int, list[dict[str, Any]]], list[dict[str, Any]]],
    distill_phase: Callable[[int, list[dict[str, Any]]], dict[str, Any]],
    clear_cache: Callable[[], None] = clear_cuda_cache,
    is_cancelled: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Execute strict sequential Phase A (Render) -> free -> Phase B (Enhance) -> free -> Phase C (Distill)."""
    round_summaries: list[dict[str, Any]] = []
    for round_idx, candidates in enumerate(rounds_candidates):
        if is_cancelled is not None and is_cancelled():
            break

        rendered_records = render_phase(round_idx, candidates)
        clear_cache()
        if is_cancelled is not None and is_cancelled():
            break

        enhanced_records = enhance_phase(round_idx, rendered_records)
        clear_cache()
        if is_cancelled is not None and is_cancelled():
            break

        summary = distill_phase(round_idx, enhanced_records)
        clear_cache()
        round_summaries.append(summary)

    return round_summaries
