#!/usr/bin/env python3
"""Generate resumable trackerless SVTs for one video or a directory."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.object_detection.detector import (  # noqa: E402
    detect_objects,
    load_object_detector,
    read_video_metadata,
)
from experiments.object_detection.models import (  # noqa: E402
    DEFAULT_MODEL_KEY as DEFAULT_OBJECT_MODEL,
)
from experiments.skeleton_detector.detector import (  # noqa: E402
    detect_skeletons,
    load_pose_engine,
)
from experiments.skeleton_detector.models import (  # noqa: E402
    DEFAULT_MODEL_KEY as DEFAULT_POSE_MODEL,
)
from experiments.svt_generation.pipeline import (  # noqa: E402
    generate_svt,
    is_complete_svt,
)


def _tqdm(*args: Any, **kwargs: Any):
    try:
        from tqdm.auto import tqdm
    except ImportError as error:
        raise RuntimeError(
            "tqdm is required; install experiments/svt_generation/requirements.txt"
        ) from error
    return tqdm(*args, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One video or a directory of videos.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/svt"),
        help="Destination directory (default: data/svt).",
    )
    parser.add_argument("--glob", default="*.mp4", help="Video glob for directory input.")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument(
        "--video-list", type=Path,
        help="Text file of video ids or file names (one per line) to process from the "
             "input directory instead of every video matching --glob.",
    )
    parser.add_argument(
        "--num-shards", type=int, default=1,
        help="Split the videos into this many interleaved shards (for parallel jobs).",
    )
    parser.add_argument(
        "--shard-index", type=int, default=0,
        help="Which shard this process handles, from 0 to --num-shards - 1.",
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--force", action="store_true", help="Regenerate completed outputs.")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
        help="Inference device (default: detect CUDA, then MPS, then CPU).",
    )
    parser.add_argument("--no-objects", action="store_true")
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--object-model", default=DEFAULT_OBJECT_MODEL)
    parser.add_argument("--object-confidence", type=float, default=0.2)
    parser.add_argument("--object-iou", type=float, default=0.5)
    parser.add_argument("--pose-model", default=DEFAULT_POSE_MODEL)
    parser.add_argument("--pose-runtime", choices=("auto", "rtmlib", "mmpose"), default="auto")
    parser.add_argument("--pose-confidence", type=float, default=0.3)
    return parser.parse_args(argv)


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _mps_available() -> bool:
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except (AttributeError, ImportError):
        return False


def _onnx_cuda_available() -> bool:
    try:
        import onnxruntime
        return "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except ImportError:
        return False


def resolve_devices(requested: str, pose_runtime: str) -> tuple[str, str]:
    """Return backend-specific object and pose device strings."""

    if requested == "auto":
        requested = "cuda" if _cuda_available() else "mps" if _mps_available() else "cpu"
    object_device = "0" if requested == "cuda" else requested
    if requested == "cuda":
        if pose_runtime == "rtmlib" and not _onnx_cuda_available():
            pose_device = "cpu"
        else:
            pose_device = "cuda" if pose_runtime == "rtmlib" else "cuda:0"
    elif requested == "mps":
        # Ultralytics supports MPS, while the supported pose runtimes use CPU/CUDA.
        pose_device = "cpu"
    else:
        pose_device = "cpu"
    return object_device, pose_device


def discover_videos(path: Path, pattern: str, recursive: bool) -> tuple[Path, list[Path]]:
    source = path.expanduser().resolve()
    if source.is_file():
        return source.parent, [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Input does not exist: {source}")
    iterator = source.rglob(pattern) if recursive else source.glob(pattern)
    return source, sorted(item.resolve() for item in iterator if item.is_file())


def videos_from_list(path: Path, video_list: Path, pattern: str) -> tuple[Path, list[Path]]:
    """Resolve listed ids or file names inside the input directory."""

    root = path.expanduser().resolve()
    if not root.is_dir():
        raise ValueError("--video-list requires a directory input")
    suffix = Path(pattern).suffix or ".mp4"
    names = [line.strip() for line in video_list.read_text(encoding="utf-8").splitlines()]
    videos, missing = [], []
    for name in dict.fromkeys(name for name in names if name and not name.startswith("#")):
        candidate = root / (name if Path(name).suffix else f"{name}{suffix}")
        (videos if candidate.is_file() else missing).append(candidate.resolve())
    if missing:
        shown = ", ".join(item.name for item in missing[:5])
        raise FileNotFoundError(f"{len(missing)} listed videos are missing under {root}: {shown}")
    return root, sorted(videos)


def select_shard(videos: list[Path], shard_index: int, num_shards: int) -> list[Path]:
    """Interleaved shard so each shard gets a similar mix of video lengths."""

    if num_shards < 1:
        raise ValueError("--num-shards must be at least 1")
    if not 0 <= shard_index < num_shards:
        raise ValueError("--shard-index must be between 0 and --num-shards - 1")
    return videos[shard_index::num_shards]


def output_for(video: Path, input_root: Path, output_root: Path) -> Path:
    relative = video.relative_to(input_root)
    return output_root / relative.parent / f"{video.stem}.svt.jsonl"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.no_objects and args.no_pose:
        raise ValueError("At least one of object or pose detection must be enabled.")
    if args.video_list is not None:
        input_root, videos = videos_from_list(args.input, args.video_list, args.glob)
    else:
        input_root, videos = discover_videos(args.input, args.glob, args.recursive)
    if not videos:
        raise ValueError(f"No videos matched {args.glob!r} under {args.input}")
    videos = select_shard(videos, args.shard_index, args.num_shards)
    if not videos:
        print(f"Shard {args.shard_index}/{args.num_shards} is empty; nothing to do.")
        return 0
    if args.max_videos is not None:
        if args.max_videos < 1:
            raise ValueError("--max-videos must be at least 1")
        videos = videos[: args.max_videos]
    if not videos:
        raise ValueError(f"No videos matched {args.glob!r} under {args.input}")
    output_root = args.output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    # Resolve the pose runtime before choosing its device because RTMLib and
    # MMPose use different CUDA device strings.
    pose_runtime = args.pose_runtime
    if not args.no_pose:
        from experiments.skeleton_detector.detector import resolve_runtime
        pose_runtime = resolve_runtime(pose_runtime)
    object_device, pose_device = resolve_devices(args.device, pose_runtime)
    print(f"Videos: {len(videos)}")
    print(f"Output: {output_root}")
    print(f"Object device: {object_device if not args.no_objects else 'disabled'}")
    print(f"Pose runtime/device: {pose_runtime}/{pose_device if not args.no_pose else 'disabled'}")
    if (
        not args.no_objects
        and not args.no_pose
        and args.device in {"auto", "cuda"}
        and object_device == "0"
        and pose_device == "cpu"
    ):
        print("Note: object detection uses CUDA; pose uses CPU because ONNX Runtime CUDA is unavailable.")

    object_engine = None
    object_fn = None
    if not args.no_objects:
        object_engine = load_object_detector(args.object_model)
        object_fn = partial(
            detect_objects,
            model_key=args.object_model,
            device=object_device,
            confidence_threshold=args.object_confidence,
            iou_threshold=args.object_iou,
            detector=object_engine,
        )

    pose_engine = None
    pose_fn = None
    if not args.no_pose:
        pose_runtime, pose_engine = load_pose_engine(
            model_key=args.pose_model,
            runtime=pose_runtime,
            device=pose_device,
            bbox_threshold=args.pose_confidence,
        )
        pose_fn = partial(
            detect_skeletons,
            model_key=args.pose_model,
            runtime=pose_runtime,
            device=pose_device,
            bbox_threshold=args.pose_confidence,
            engine=pose_engine,
        )

    failures_path = output_root / "failures.jsonl"
    completed = skipped = failed = 0
    video_bar = _tqdm(videos, desc="videos", unit="video")
    for video in video_bar:
        output = output_for(video, input_root, output_root)
        if not args.force and is_complete_svt(output):
            skipped += 1
            video_bar.set_postfix(done=completed, skipped=skipped, failed=failed)
            continue
        try:
            metadata = read_video_metadata(video)
            total_frames = int(metadata["frame_count"])
            if args.max_frames is not None:
                total_frames = min(total_frames, args.max_frames)
            with _tqdm(total=total_frames, desc=f"{video.stem} objects", unit="frame", leave=False,
                       disable=args.no_objects) as object_bar:
                with _tqdm(total=total_frames, desc=f"{video.stem} pose", unit="frame", leave=False,
                           disable=args.no_pose) as pose_bar:
                    summary = generate_svt(
                        video,
                        output,
                        object_detector=object_fn,
                        pose_detector=pose_fn,
                        video_metadata=metadata,
                        object_model=None if args.no_objects else args.object_model,
                        pose_model=None if args.no_pose else args.pose_model,
                        pose_runtime=None if args.no_pose else pose_runtime,
                        max_frames=args.max_frames,
                        object_progress=object_bar.update,
                        pose_progress=pose_bar.update,
                    )
            completed += 1
            video_bar.set_description(f"videos ({video.name}: {summary['detections']} detections)")
        except Exception as error:  # keep a large batch resumable
            failed += 1
            failure = {"video": str(video), "output": str(output), "error": repr(error)}
            with failures_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(failure) + "\n")
            video_bar.write(f"FAILED {video}: {error}")
            if args.fail_fast:
                raise
        video_bar.set_postfix(done=completed, skipped=skipped, failed=failed)
    print(f"Finished: {completed} generated, {skipped} skipped, {failed} failed")
    if failed:
        print(f"Failure log: {failures_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"SVT generation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
