#!/usr/bin/env python3
"""Run open-vocabulary object detection over a video."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.object_detection.detector import (  # noqa: E402
    detect_objects,
    make_detection_document,
    write_detection_output,
)
from experiments.object_detection.models import (  # noqa: E402
    DEFAULT_MODEL_KEY,
    MODELS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video path.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output .jsonl or .json path (default: outputs/VIDEO.objects.jsonl).",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default=DEFAULT_MODEL_KEY,
        help=f"Reusable model key (default: {DEFAULT_MODEL_KEY}).",
    )
    parser.add_argument(
        "--model-name",
        help="Display/key name for a custom model supplied with --model-link.",
    )
    parser.add_argument(
        "--model-link",
        help="URL or local path for an Ultralytics-compatible YOLO-World checkpoint.",
    )
    parser.add_argument("--device", help="Inference device, such as cpu, mps, or 0.")
    parser.add_argument("--confidence-threshold", type=float, default=0.2)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--render",
        nargs="?",
        const=True,
        type=Path,
        help="Also render an annotated MP4, optionally at the supplied path.",
    )
    parser.add_argument("--indent", type=int, default=None)
    return parser.parse_args()


def default_output_path(video_path: Path) -> Path:
    return Path(__file__).resolve().parent / "outputs" / f"{video_path.stem}.objects.jsonl"


def main() -> int:
    args = parse_args()
    video_path = args.video.expanduser().resolve()
    output_path = (args.output or default_output_path(video_path)).expanduser().resolve()
    frames = detect_objects(
        video_path,
        model_key=args.model,
        model_name=args.model_name,
        model_link=args.model_link,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
        iou_threshold=args.iou_threshold,
        max_frames=args.max_frames,
    )
    document = make_detection_document(
        video_path,
        frames,
        model_key=args.model,
        model_name=args.model_name,
        model_link=args.model_link,
    )
    write_detection_output(output_path, document, indent=args.indent)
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
            output_path,
            render_path,
            stop_after_last_annotation=args.max_frames is not None,
        )
        print(f"Wrote annotated video to {rendered}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"object detection failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
