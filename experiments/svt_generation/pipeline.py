"""Generate trackerless, frame-indexed SVT JSONL files."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "svt.frame_detections.v1"


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _box(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    result = [_finite_number(item) for item in value[:4]]
    if any(item is None for item in result):
        return None
    return [round(float(item), 3) for item in result]


def _keypoints(detection: dict[str, Any]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for point in detection.get("keypoints", []):
        if not isinstance(point, dict) or not isinstance(point.get("label"), str):
            continue
        x = _finite_number(point.get("x"))
        y = _finite_number(point.get("y"))
        confidence = _finite_number(point.get("confidence"))
        if x is None or y is None or confidence is None:
            continue
        result[point["label"]] = [round(x, 3), round(y, 3), round(confidence, 6)]
    return result


def merge_detections(
    object_frames: Iterable[dict[str, Any]],
    pose_frames: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge frame-local object and pose detections without inventing identity."""

    objects = {
        int(frame["frame_number"]): frame
        for frame in object_frames
        if "frame_number" in frame
    }
    poses = {
        int(frame["frame_number"]): frame
        for frame in pose_frames
        if "frame_number" in frame
    }
    rows: list[dict[str, Any]] = []
    for frame_number in sorted(set(objects) | set(poses)):
        pose_detections = poses.get(frame_number, {}).get("detections", [])
        valid_poses = [
            detection
            for detection in pose_detections
            if isinstance(detection, dict) and _box(detection.get("bbox")) is not None
        ]
        frame_rows: list[dict[str, Any]] = []

        for detection in objects.get(frame_number, {}).get("detections", []):
            if not isinstance(detection, dict):
                continue
            category = detection.get("category")
            bbox = _box(detection.get("bbox"))
            # Prefer RTMPose's person box when a pose exists in this frame. Keep the
            # object detector's person when pose detection missed it.
            if category == "person" and valid_poses:
                continue
            if not isinstance(category, str) or bbox is None:
                continue
            row: dict[str, Any] = {
                "frame": frame_number,
                "cls": category,
                "box": bbox,
            }
            score = _finite_number(detection.get("detection_confidence"))
            if score is not None:
                row["score"] = round(score, 6)
            if isinstance(detection.get("matched_prompt"), str):
                row["matched_prompt"] = detection["matched_prompt"]
            frame_rows.append(row)

        for detection in valid_poses:
            row = {
                "frame": frame_number,
                "cls": "person",
                "box": _box(detection.get("bbox")),
            }
            score = _finite_number(detection.get("detection_confidence"))
            if score is not None:
                row["score"] = round(score, 6)
            pose_confidence = _finite_number(detection.get("pose_confidence"))
            if pose_confidence is not None:
                row["pose_score"] = round(pose_confidence, 6)
            keypoints = _keypoints(detection)
            if keypoints:
                row["kp"] = keypoints
            frame_rows.append(row)

        for detection_id, row in enumerate(frame_rows):
            row["detection_id"] = detection_id
            rows.append(row)
    return rows


def metadata_record(
    video_path: Path,
    video_metadata: dict[str, int | float],
    *,
    output_path: Path,
    max_frames: int | None,
    object_model: str | None,
    pose_model: str | None,
    pose_runtime: str | None,
) -> dict[str, Any]:
    frame_count = int(video_metadata.get("frame_count", 0))
    n_frames = min(frame_count, max_frames) if max_frames is not None else frame_count
    try:
        stored_video = os.path.relpath(video_path, output_path.parent)
    except ValueError:
        stored_video = str(video_path)
    return {
        "_meta": {
            "schema_version": SCHEMA_VERSION,
            "fps": float(video_metadata.get("fps", 0.0)),
            "width": int(video_metadata.get("width", 0)),
            "height": int(video_metadata.get("height", 0)),
            "n_frames": n_frames,
            "tracked": False,
            "complete": True,
            "video": stored_video,
            "object_model": object_model,
            "pose_model": pose_model,
            "pose_runtime": pose_runtime,
        }
    }


def write_svt_atomic(
    output_path: str | Path,
    metadata: dict[str, Any],
    rows: Iterable[dict[str, Any]],
) -> Path:
    """Write a complete file beside its destination, then atomically publish it."""

    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(metadata, allow_nan=False) + "\n")
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def is_complete_svt(path: str | Path) -> bool:
    """Return true only for an atomically finalized trackerless SVT."""

    candidate = Path(path)
    if not candidate.is_file():
        return False
    try:
        with candidate.open(encoding="utf-8") as stream:
            first = json.loads(stream.readline())
    except (OSError, json.JSONDecodeError):
        return False
    meta = first.get("_meta", {}) if isinstance(first, dict) else {}
    return (
        meta.get("schema_version") == SCHEMA_VERSION
        and meta.get("tracked") is False
        and meta.get("complete") is True
    )


def generate_svt(
    video_path: str | Path,
    output_path: str | Path,
    *,
    object_detector: Callable[..., list[dict[str, Any]]] | None,
    pose_detector: Callable[..., list[dict[str, Any]]] | None,
    video_metadata: dict[str, int | float],
    object_model: str | None,
    pose_model: str | None,
    pose_runtime: str | None,
    max_frames: int | None = None,
    object_progress: Callable[[], None] | None = None,
    pose_progress: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Generate one SVT and return a compact run summary."""

    video = Path(video_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    started = time.monotonic()
    object_frames = (
        object_detector(
            video,
            max_frames=max_frames,
            progress_callback=object_progress,
        )
        if object_detector is not None
        else []
    )
    pose_frames = (
        pose_detector(
            video,
            max_frames=max_frames,
            progress_callback=pose_progress,
        )
        if pose_detector is not None
        else []
    )
    rows = merge_detections(object_frames, pose_frames)
    metadata = metadata_record(
        video,
        video_metadata,
        output_path=output,
        max_frames=max_frames,
        object_model=object_model,
        pose_model=pose_model,
        pose_runtime=pose_runtime,
    )
    write_svt_atomic(output, metadata, rows)
    return {
        "video": str(video),
        "output": str(output),
        "detections": len(rows),
        "elapsed_s": round(time.monotonic() - started, 3),
    }
