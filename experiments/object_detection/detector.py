"""Video-to-JSONL open-vocabulary object detection using YOLO-World."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
from pathlib import Path
from typing import Any, Iterator

from .models import DEFAULT_MODEL_KEY, ObjectModelSpec, get_model_spec


ALIAS_NMS_IOU_THRESHOLD = 0.8


def _require_opencv() -> Any:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required. Follow experiments/object_detection/README.md."
        ) from error
    return cv2


def _make_detector(model: ObjectModelSpec) -> Any:
    try:
        from ultralytics import YOLOWorld
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required. Follow experiments/object_detection/README.md."
        ) from error

    weights = model.weights
    weights_path = Path(weights).expanduser()
    if (
        "://" not in weights
        and not weights_path.is_absolute()
        and weights_path.parent == Path(".")
    ):
        # Passing an explicit cache destination prevents Ultralytics from
        # placing downloaded checkpoints in the repository root.
        cache_dir = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "model_cache"
            / "ultralytics"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        weights = str(cache_dir / weights_path.name)
    detector = YOLOWorld(weights)
    prompts, _ = model.prompt_vocabulary()
    detector.set_classes(list(prompts))
    return detector


def read_video_metadata(video_path: str | Path) -> dict[str, int | float]:
    cv2 = _require_opencv()
    path = Path(video_path).expanduser().resolve()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    return {
        "fps": fps if math.isfinite(fps) and fps > 0 else 0.0,
        "frame_count": max(frame_count, 0),
        "width": max(width, 0),
        "height": max(height, 0),
    }


def _serialize_detection(
    bbox: list[float] | tuple[float, ...],
    confidence: float,
    class_index: int,
    model: ObjectModelSpec,
    detection_index: int,
) -> dict[str, object]:
    prompts, categories = model.prompt_vocabulary()
    if class_index < 0 or class_index >= len(prompts):
        raise ValueError(f"Detector returned invalid class index {class_index}")
    return {
        "detection_index": detection_index,
        "category": categories[class_index],
        "matched_prompt": prompts[class_index],
        "bbox": [round(float(value), 3) for value in bbox[:4]],
        "detection_confidence": round(float(confidence), 6),
    }


def _detections_from_result(
    result: Any, model: ObjectModelSpec
) -> list[dict[str, object]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy = boxes.xyxy.cpu().tolist()
    scores = boxes.conf.cpu().tolist()
    classes = boxes.cls.cpu().tolist()
    detections = [
        _serialize_detection(box, score, int(class_index), model, index)
        for index, (box, score, class_index) in enumerate(zip(xyxy, scores, classes))
    ]
    return _deduplicate_alias_detections(detections)


def _bbox_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _deduplicate_alias_detections(
    detections: list[dict[str, object]],
    iou_threshold: float = ALIAS_NMS_IOU_THRESHOLD,
) -> list[dict[str, object]]:
    """Suppress duplicate boxes produced by aliases of one canonical class."""

    kept: list[dict[str, object]] = []
    for detection in sorted(
        detections,
        key=lambda item: float(item.get("detection_confidence", 0.0)),
        reverse=True,
    ):
        bbox = detection.get("bbox")
        category = detection.get("category")
        if not isinstance(bbox, list) or len(bbox) < 4:
            kept.append(detection)
            continue
        duplicate = any(
            previous.get("category") == category
            and isinstance(previous.get("bbox"), list)
            and _bbox_iou(bbox, previous["bbox"]) >= iou_threshold
            for previous in kept
        )
        if not duplicate:
            kept.append(detection)
    for index, detection in enumerate(kept):
        detection["detection_index"] = index
    return kept


def _video_frame_records(
    video_path: Path,
    detector: Any,
    model: ObjectModelSpec,
    *,
    fps: float,
    confidence_threshold: float,
    iou_threshold: float,
    device: str | None,
    max_frames: int | None,
    progress_callback: Callable[[], None] | None = None,
) -> Iterator[dict[str, object]]:
    cv2 = _require_opencv()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    try:
        frame_number = 0
        while max_frames is None or frame_number < max_frames:
            ok, image = capture.read()
            if not ok:
                break
            results = detector.predict(
                source=image,
                conf=confidence_threshold,
                iou=iou_threshold,
                device=device,
                verbose=False,
            )
            result = results[0] if results else None
            yield {
                "frame_number": frame_number,
                "timestamp_seconds": round(frame_number / fps, 6) if fps > 0 else None,
                "detections": _detections_from_result(result, model)
                if result is not None
                else [],
            }
            if progress_callback is not None:
                progress_callback()
            frame_number += 1
    finally:
        capture.release()


def detect_objects(
    video_path: str | Path,
    *,
    model_key: str = DEFAULT_MODEL_KEY,
    model_name: str | None = None,
    model_link: str | Path | None = None,
    device: str | None = None,
    confidence_threshold: float = 0.2,
    iou_threshold: float = 0.5,
    max_frames: int | None = None,
    progress_callback: Callable[[], None] | None = None,
    detector: Any | None = None,
) -> list[dict[str, object]]:
    """Detect AGQA-normalized objects in every decoded video frame.

    Detection indices are frame-local. This function performs no tracking and
    therefore deliberately does not emit misleading ``track_id`` values.
    """

    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1")

    model = get_model_spec(
        model_key, model_name=model_name, model_link=model_link
    )
    metadata = read_video_metadata(path)
    detector = detector or _make_detector(model)
    return list(
        _video_frame_records(
            path,
            detector,
            model,
            fps=float(metadata["fps"]),
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            device=device,
            max_frames=max_frames,
            progress_callback=progress_callback,
        )
    )


def load_object_detector(
    model_key: str = DEFAULT_MODEL_KEY,
    *,
    model_name: str | None = None,
    model_link: str | Path | None = None,
) -> Any:
    """Load and configure a reusable detector for processing many videos."""

    model = get_model_spec(
        model_key, model_name=model_name, model_link=model_link
    )
    return _make_detector(model)


def make_detection_document(
    video_path: str | Path,
    frames: list[dict[str, object]],
    *,
    model_key: str = DEFAULT_MODEL_KEY,
    model_name: str | None = None,
    model_link: str | Path | None = None,
) -> dict[str, object]:
    path = Path(video_path).expanduser().resolve()
    model = get_model_spec(
        model_key, model_name=model_name, model_link=model_link
    )
    return {
        "schema_version": "svt.object_detections.v1",
        "source_video": str(path),
        "coordinate_system": {
            "units": "pixels",
            "origin": "top_left",
            "x_direction": "right",
            "y_direction": "down",
        },
        "video": read_video_metadata(path),
        "model": model.to_json(),
        "frames": frames,
    }


def write_detection_output(
    output_path: str | Path,
    document: dict[str, object],
    *,
    indent: int | None = None,
) -> Path:
    """Write a full JSON document or metadata-plus-frame JSONL records."""

    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".jsonl":
        metadata = {key: value for key, value in document.items() if key != "frames"}
        records = [{"record_type": "metadata", **metadata}]
        records.extend(
            {"record_type": "frame", **frame}
            for frame in document.get("frames", [])
            if isinstance(frame, dict)
        )
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
    else:
        path.write_text(
            json.dumps(document, indent=indent, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return path
