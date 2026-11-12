#!/usr/bin/env python3
"""Render generic SVT-style JSON annotations over a source video."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def _require_opencv() -> Any:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required to render annotation videos.") from error
    return cv2


def _trackerless_entity(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one frame-local SVT row to the visualizer entity schema."""

    entity: dict[str, Any] = {
        "category": record.get("cls", "object"),
        "bbox": record.get("box"),
    }
    if isinstance(record.get("score"), (int, float)):
        entity["detection_confidence"] = record["score"]
    if isinstance(record.get("pose_score"), (int, float)):
        entity["pose_confidence"] = record["pose_score"]
    if isinstance(record.get("matched_prompt"), str):
        entity["matched_prompt"] = record["matched_prompt"]

    keypoints = []
    for label, coordinates in (record.get("kp") or {}).items():
        if not isinstance(label, str) or not isinstance(coordinates, (list, tuple)):
            continue
        if len(coordinates) < 2:
            continue
        point = {
            "label": label,
            "x": coordinates[0],
            "y": coordinates[1],
            "confidence": coordinates[2] if len(coordinates) >= 3 else 1.0,
        }
        keypoints.append(point)
    if keypoints:
        entity["keypoints"] = keypoints
    return entity


def _add_known_pose_model(metadata: dict[str, Any]) -> None:
    """Add skeleton edges when an SVT names a model known to this repository."""

    pose_model = metadata.get("pose_model")
    if not isinstance(pose_model, str) or isinstance(metadata.get("model"), dict):
        return
    try:
        from experiments.skeleton_detector.models import get_model_spec

        metadata["model"] = get_model_spec(pose_model).to_json()
    except (ImportError, ValueError):
        # Unknown third-party models still render boxes and keypoint dots.
        return


def _load_jsonl(path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    frames: list[dict[str, Any]] = []
    trackerless_frames: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"JSONL record at {path}:{line_number} must be an object")
            record_type = record.get("record_type")
            if isinstance(record.get("_meta"), dict):
                metadata.update(record["_meta"])
            elif record_type == "metadata":
                metadata.update(
                    {key: value for key, value in record.items() if key != "record_type"}
                )
            elif record_type == "frame" or "frame_number" in record:
                frames.append(
                    {key: value for key, value in record.items() if key != "record_type"}
                )
            elif isinstance(record.get("frame"), int) and "cls" in record:
                frame_number = int(record["frame"])
                frame = trackerless_frames.setdefault(
                    frame_number,
                    {"frame_number": frame_number, "detections": []},
                )
                frame["detections"].append(_trackerless_entity(record))
            else:
                raise ValueError(
                    f"JSONL record at {path}:{line_number} is neither metadata nor a frame"
                )
    if trackerless_frames:
        if frames:
            raise ValueError(
                f"JSONL at {path} mixes grouped frames with frame-local SVT rows"
            )
        frames = [trackerless_frames[number] for number in sorted(trackerless_frames)]
        _add_known_pose_model(metadata)
    return {**metadata, "frames": frames}


def _load_annotations(annotations: str | Path | dict | list) -> dict[str, Any]:
    if isinstance(annotations, (str, Path)):
        path = Path(annotations).expanduser().resolve()
        if path.suffix.lower() == ".jsonl":
            annotations = _load_jsonl(path)
        else:
            with path.open(encoding="utf-8") as stream:
                annotations = json.load(stream)
    if isinstance(annotations, list):
        return {"frames": annotations}
    if not isinstance(annotations, dict) or not isinstance(
        annotations.get("frames"), list
    ):
        raise ValueError("Annotations must be a frame list or an object with 'frames'.")
    return annotations


def _source_label(
    source: str | Path | dict | list, document: dict[str, Any], index: int
) -> str:
    if isinstance(source, (str, Path)):
        return Path(source).stem
    schema = document.get("schema_version")
    if isinstance(schema, str):
        return schema.removeprefix("svt.").removesuffix(".v1")
    return f"annotations-{index + 1}"


def _load_annotation_sources(
    annotations: str | Path | dict | list,
) -> list[tuple[str, dict[str, Any]]]:
    # Preserve the original API where a list of frame dictionaries is one
    # annotation document. Any other list is interpreted as multiple sources.
    if isinstance(annotations, list) and (
        not annotations
        or all(
            isinstance(item, dict) and isinstance(item.get("frame_number"), int)
            for item in annotations
        )
    ):
        sources: list[str | Path | dict | list] = [annotations]
    elif isinstance(annotations, list):
        sources = annotations
    else:
        sources = [annotations]
    if not sources:
        raise ValueError("At least one annotation source is required")
    documents = []
    for index, source in enumerate(sources):
        document = _load_annotations(source)
        documents.append((_source_label(source, document, index), document))
    return documents


def _entity_color(
    entity: dict[str, Any], namespace: str = ""
) -> tuple[int, int, int]:
    identity = str(
        entity.get("track_id")
        or entity.get("detection_index")
        or entity.get("category")
        or "annotation"
    )
    digest = hashlib.sha256(f"{namespace}:{identity}".encode("utf-8")).digest()
    return tuple(80 + channel % 176 for channel in digest[:3])


def _entities(frame: dict[str, Any]) -> list[dict[str, Any]]:
    values = frame.get("objects", frame.get("detections", []))
    return [value for value in values if isinstance(value, dict)]


def _points(entity: dict[str, Any]) -> list[dict[str, Any]]:
    values = entity.get("keypoints")
    if values is None and isinstance(entity.get("pose"), dict):
        values = entity["pose"].get("keypoints", [])
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, dict)]


def _display_label(
    entity: dict[str, Any], source_label: str | None = None
) -> str:
    category = str(
        entity.get("category")
        or entity.get("class_name")
        or entity.get("label")
        or "object"
    )
    identity = entity.get("track_id")
    confidence = entity.get("detection_confidence")
    parts = [f"{source_label}: {category}" if source_label else category]
    if identity is not None:
        parts.append(str(identity))
    if isinstance(confidence, (int, float)):
        parts.append(f"{confidence:.2f}")
    return " | ".join(parts)


def _draw_entity(
    cv2: Any,
    image: Any,
    entity: dict[str, Any],
    edges: Iterable[tuple[str, str]],
    keypoint_threshold: float,
    draw_keypoint_labels: bool,
    source_label: str | None,
    color_namespace: str,
) -> None:
    color = _entity_color(entity, color_namespace)
    bbox = entity.get("bbox")
    if isinstance(bbox, list) and len(bbox) >= 4 and all(
        isinstance(value, (int, float)) for value in bbox[:4]
    ):
        x1, y1, x2, y2 = (int(round(value)) for value in bbox[:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            _display_label(entity, source_label),
            (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    visible: dict[str, tuple[int, int]] = {}
    for point in _points(entity):
        confidence = point.get("confidence", 1.0)
        if not isinstance(confidence, (int, float)) or confidence < keypoint_threshold:
            continue
        x, y = point.get("x"), point.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            continue
        label = str(point.get("label", point.get("index", "point")))
        location = (int(round(x)), int(round(y)))
        visible[label] = location

    for start, end in edges:
        if start in visible and end in visible:
            cv2.line(image, visible[start], visible[end], color, 2, cv2.LINE_AA)

    for label, location in visible.items():
        cv2.circle(image, location, 4, color, -1, cv2.LINE_AA)
        if draw_keypoint_labels:
            cv2.putText(
                image,
                label,
                (location[0] + 5, location[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_AA,
            )


def render_annotations(
    video_path: str | Path,
    annotations: str | Path | dict | list,
    output_path: str | Path,
    *,
    keypoint_threshold: float = 0.3,
    draw_keypoint_labels: bool = True,
    stop_after_last_annotation: bool = False,
) -> Path:
    """Render one or more JSON/JSONL annotation sources to a single MP4."""

    if not 0 <= keypoint_threshold <= 1:
        raise ValueError("keypoint_threshold must be between 0 and 1")
    cv2 = _require_opencv()
    video = Path(video_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    documents = _load_annotation_sources(annotations)
    layers = []
    for label, document in documents:
        frame_annotations = {
            int(frame["frame_number"]): frame
            for frame in document["frames"]
            if isinstance(frame, dict) and isinstance(frame.get("frame_number"), int)
        }
        raw_edges = document.get("model", {}).get("skeleton_edges", [])
        edges = [
            (str(edge[0]), str(edge[1]))
            for edge in raw_edges
            if isinstance(edge, (list, tuple)) and len(edge) == 2
        ]
        layers.append((label, frame_annotations, edges))
    last_annotated_frame = max(
        (max(frame_annotations, default=-1) for _, frame_annotations, _ in layers),
        default=-1,
    )
    show_source_labels = len(layers) > 1

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Video metadata is invalid: {video}")

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output}")

    try:
        frame_number = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            for label, frame_annotations, edges in layers:
                frame = frame_annotations.get(frame_number)
                if frame is not None:
                    for entity in _entities(frame):
                        _draw_entity(
                            cv2,
                            image,
                            entity,
                            edges,
                            keypoint_threshold,
                            draw_keypoint_labels,
                            label if show_source_labels else None,
                            label,
                        )
            cv2.putText(
                image,
                f"frame {frame_number}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(image)
            if stop_after_last_annotation and frame_number >= last_annotated_frame:
                break
            frame_number += 1
    finally:
        capture.release()
        writer.release()

    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Source video path.")
    parser.add_argument(
        "annotations",
        type=Path,
        nargs="+",
        help="One or more annotation JSON/JSONL paths.",
    )
    parser.add_argument("output", type=Path, help="Annotated MP4 output path.")
    parser.add_argument(
        "--keypoint-threshold",
        type=float,
        default=0.3,
        help="Only draw points at or above this confidence (default: 0.3).",
    )
    parser.add_argument(
        "--no-keypoint-labels",
        action="store_true",
        help="Draw points without their text labels.",
    )
    parser.add_argument(
        "--stop-after-last-annotation",
        action="store_true",
        help="End the output after the final frame represented in the JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = render_annotations(
        args.video,
        args.annotations,
        args.output,
        keypoint_threshold=args.keypoint_threshold,
        draw_keypoint_labels=not args.no_keypoint_labels,
        stop_after_last_annotation=args.stop_after_last_annotation,
    )
    print(f"Wrote annotated video to {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"visualization failed: {error}")
        raise SystemExit(1) from error
