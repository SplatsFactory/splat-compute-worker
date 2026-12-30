"""Self-contained Google Colab zipapp entrypoint for `splat_gpu_kernels`.

Reads `/content/job_inputs/submission.json` (or `--job-dir`), installs missing packages using
the SHA-256 verified prebuilt AOT CUDA `gsplat` wheel manifest, runs `reconstruct`, `train`,
or `refine`, writes redacted NDJSON events to `/content/job_out/events.jsonl`, and leaves
`/content/job_out/DONE` and `/content/job_out/EXIT_STATUS` on exit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .cli import EXIT_STATUS_NAME, run_job_dir, write_exit_status

DEFAULT_INPUT_DIR = Path("/content/job_inputs")
DEFAULT_OUT_DIR = Path("/content/job_out")
DEFAULT_EVENTS_PATH = DEFAULT_OUT_DIR / "events.jsonl"
DEFAULT_DONE_PATH = DEFAULT_OUT_DIR / "DONE"
DEFAULT_MAX_WALL_SECONDS = 12 * 60 * 60
COLAB_SUPPORTED_REFINE_MODELS = frozenset({"difix_ref"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splat-colab-payload",
        description="Stateless Google Colab GPU compute payload (reconstruct | train | refine).",
    )
    parser.add_argument(
        "--job-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Job input directory containing submission.json (default: /content/job_inputs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output artifact directory (default: /content/job_out).",
    )
    parser.add_argument(
        "--events-file",
        "--events-out",
        dest="events_file",
        type=Path,
        default=None,
        help="NDJSON events output path (default: <output-dir>/events.jsonl).",
    )
    parser.add_argument(
        "--done-file",
        type=Path,
        default=None,
        help="Completion marker path (default: <output-dir>/DONE).",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="Skip automatic pip/wheel installation of missing packages.",
    )
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=DEFAULT_MAX_WALL_SECONDS,
        help="Stop the job after this many seconds (default: 43200, 12 hours; 0 disables).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_dir: Path = args.output_dir
    events_file = args.events_file if args.events_file is not None else (output_dir / "events.jsonl")
    done_file = args.done_file if args.done_file is not None else (output_dir / "DONE")

    try:
        exit_code = run_job_dir(
            job_dir=args.job_dir,
            output_dir=output_dir,
            events_file=events_file,
            done_file=done_file,
            install_missing=not args.no_install,
            supported_refine_models=COLAB_SUPPORTED_REFINE_MODELS,
            runtime_label="Colab",
            train_ply_prefix="colab_gsplat",
            refine_ply_prefix="colab_refined",
            max_wall_seconds=args.max_wall_seconds,
        )
    except BaseException:
        if not (output_dir / EXIT_STATUS_NAME).exists():
            write_exit_status(output_dir, 1, "crashed")
        raise
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
