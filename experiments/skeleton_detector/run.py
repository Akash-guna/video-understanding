#!/usr/bin/env python3
"""Command-line driver for the RTMPose skeleton experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.skeleton_detector.detector import (  # noqa: E402
    detect_skeletons,
    make_detection_document,
)
from experiments.skeleton_detector.models import (  # noqa: E402
    DEFAULT_MODEL_KEY,
    MODELS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect RTMPose Body26 skeletons in a video and write JSON."
    )
    parser.add_argument("video", type=Path, help="Input video path.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path (default: experiments/skeleton_detector/outputs/...).",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default=DEFAULT_MODEL_KEY,
        help=f"Reusable model key (default: {DEFAULT_MODEL_KEY}).",
    )
    parser.add_argument(
        "--device",
        help="MMPose device, for example cpu or cuda:0. Omit for auto-selection.",
    )
    parser.add_argument(
        "--runtime",
        choices=("auto", "rtmlib", "mmpose"),
        default="auto",
        help="Inference runtime (default: auto; uses rtmlib when MMPose is absent).",
    )
    parser.add_argument(
        "--bbox-threshold",
        type=float,
        default=0.3,
        help="Minimum person detector confidence (default: 0.3).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Stop after this many frames; useful for quick experiments.",
    )
    parser.add_argument(
        "--render",
        nargs="?",
        const=True,
        type=Path,
        help="Also render an annotated MP4, optionally at the supplied path.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=None,
        help="Pretty-print JSON with this indentation level.",
    )
    return parser.parse_args()


def default_output_path(video_path: Path) -> Path:
    output_dir = Path(__file__).resolve().parent / "outputs"
    return output_dir / f"{video_path.stem}.skeletons.json"


def main() -> int:
    args = parse_args()
    video_path = args.video.expanduser().resolve()
    output_path = (args.output or default_output_path(video_path)).expanduser().resolve()

    frames = detect_skeletons(
        video_path,
        model_key=args.model,
        runtime=args.runtime,
        device=args.device,
        bbox_threshold=args.bbox_threshold,
        max_frames=args.max_frames,
    )
    document = make_detection_document(
        video_path, frames, model_key=args.model, runtime=args.runtime
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, indent=args.indent, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(frames)} frame records to {output_path}")

    if args.render:
        from utils.video_visualizer import render_annotations

        render_path = (
            args.render
            if isinstance(args.render, Path)
            else output_path.with_suffix(".annotated.mp4")
        )
        rendered = render_annotations(
            video_path,
            document,
            render_path,
            stop_after_last_annotation=args.max_frames is not None,
        )
        print(f"Wrote annotated video to {rendered}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"skeleton detection failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
