"""Video-to-JSON skeleton detection using MMPose."""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
from itertools import islice
import math
import os
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Iterator

from .models import DEFAULT_MODEL_KEY, PoseModelSpec, get_model_spec


def _require_opencv() -> Any:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required. Follow experiments/skeleton_detector/README.md "
            "to install the experiment dependencies."
        ) from error
    return cv2


def _make_inferencer(model: PoseModelSpec, device: str | None) -> Any:
    try:
        from mmpose.apis import MMPoseInferencer
    except ImportError as error:
        raise RuntimeError(
            "MMPose is required. Follow experiments/skeleton_detector/README.md "
            "to install the OpenMMLab dependencies."
        ) from error

    return MMPoseInferencer(
        pose2d=model.config_name,
        pose2d_weights=model.checkpoint_url,
        det_model=model.detector_model,
        device=device,
    )


def resolve_runtime(runtime: str) -> str:
    """Resolve the requested inference runtime to an installed implementation."""

    if runtime not in {"auto", "mmpose", "rtmlib"}:
        raise ValueError("runtime must be one of: auto, mmpose, rtmlib")
    if runtime != "auto":
        return runtime
    if find_spec("mmpose") is not None:
        return "mmpose"
    if find_spec("rtmlib") is not None:
        return "rtmlib"
    raise RuntimeError(
        "No pose runtime is installed. Install rtmlib/onnxruntime or the full "
        "MMPose stack as described in experiments/skeleton_detector/README.md."
    )


def _rtmlib_results(
    video_path: Path,
    model: PoseModelSpec,
    device: str | None,
    bbox_threshold: float,
    engines: tuple[Any, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield MMPose-shaped predictions using the lightweight ONNX runtime."""

    cv2 = _require_opencv()
    try:
        from rtmlib import RTMPose, YOLOX
    except ImportError as error:
        raise RuntimeError(
            "rtmlib and onnxruntime are required for the lightweight runtime."
        ) from error

    if engines is None:
        detector, pose_estimator = _make_rtmlib_engines(
            model, device, bbox_threshold
        )
    else:
        detector, pose_estimator = engines

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            bboxes = detector(image)
            keypoints, scores = pose_estimator(image, bboxes=bboxes)
            predictions = []
            for index, bbox in enumerate(bboxes):
                if index >= len(keypoints):
                    break
                predictions.append(
                    {
                        "bbox": bbox.tolist(),
                        # rtmlib's YOLOX API filters by score but currently
                        # returns boxes without their original confidence.
                        "bbox_score": None,
                        "keypoints": keypoints[index].tolist(),
                        "keypoint_scores": scores[index].tolist(),
                    }
                )
            yield {"predictions": [predictions]}
    finally:
        capture.release()


def _make_rtmlib_engines(
    model: PoseModelSpec,
    device: str | None,
    bbox_threshold: float,
) -> tuple[Any, Any]:
    try:
        from rtmlib import RTMPose, YOLOX
    except ImportError as error:
        raise RuntimeError(
            "rtmlib and onnxruntime are required for the lightweight runtime."
        ) from error

    runtime_device = device or "cpu"
    model_cache = Path(__file__).resolve().parents[2] / "data" / "model_cache" / "rtmlib"
    os.environ.setdefault("TORCH_HOME", str(model_cache))
    detector = YOLOX(
        model.detector_onnx_url,
        model_input_size=(640, 640),
        det_mode="human",
        score_thr=bbox_threshold,
        backend="onnxruntime",
        device=runtime_device,
    )
    pose_estimator = RTMPose(
        model.onnx_url,
        model_input_size=model.input_size,
        backend="onnxruntime",
        device=runtime_device,
    )
    return detector, pose_estimator


def read_video_metadata(video_path: str | Path) -> dict[str, int | float]:
    """Read video properties without decoding the complete video."""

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


def _first_scalar(value: Any, default: float = 0.0) -> float:
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, (list, tuple)) and value:
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_bbox(instance: dict[str, Any]) -> list[float] | None:
    value = instance.get("bbox", instance.get("bboxes"))
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        return [round(float(coordinate), 3) for coordinate in value[:4]]
    except (TypeError, ValueError):
        return None


def _instances_from_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    predictions = result.get("predictions", [])
    if (
        isinstance(predictions, list)
        and len(predictions) == 1
        and isinstance(predictions[0], list)
    ):
        predictions = predictions[0]
    if not isinstance(predictions, list):
        return []
    return [item for item in predictions if isinstance(item, dict)]


def _keypoints_from_instance(
    instance: dict[str, Any], model: PoseModelSpec
) -> list[dict[str, object]]:
    coordinates = instance.get("keypoints", [])
    scores = instance.get("keypoint_scores", instance.get("keypoints_visible", []))
    if hasattr(coordinates, "tolist"):
        coordinates = coordinates.tolist()
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    if len(coordinates) == 1 and isinstance(coordinates[0], list):
        first = coordinates[0]
        if first and isinstance(first[0], list):
            coordinates = first
    if len(scores) == 1 and isinstance(scores[0], list):
        scores = scores[0]

    points: list[dict[str, object]] = []
    for index, name in enumerate(model.keypoint_names):
        if index >= len(coordinates):
            break
        coordinate = coordinates[index]
        if not isinstance(coordinate, (list, tuple)) or len(coordinate) < 2:
            continue
        score = scores[index] if index < len(scores) else (
            coordinate[2] if len(coordinate) > 2 else 0.0
        )
        points.append(
            {
                "index": index,
                "label": name,
                "x": round(float(coordinate[0]), 3),
                "y": round(float(coordinate[1]), 3),
                "confidence": round(float(score), 6),
            }
        )
    return points


def _serialize_instance(
    instance: dict[str, Any], model: PoseModelSpec, detection_index: int
) -> dict[str, object]:
    keypoints = _keypoints_from_instance(instance, model)
    confident_scores = [
        float(point["confidence"])
        for point in keypoints
        if float(point["confidence"]) > 0
    ]
    bbox_score = instance.get("bbox_score", instance.get("bbox_scores", 0.0))
    detection_confidence = (
        None if bbox_score is None else round(_first_scalar(bbox_score), 6)
    )
    return {
        "detection_index": detection_index,
        "category": "person",
        "bbox": _normalize_bbox(instance),
        "detection_confidence": detection_confidence,
        "pose_confidence": round(fmean(confident_scores), 6)
        if confident_scores
        else 0.0,
        "keypoints": keypoints,
    }


def _frame_records(
    results: Iterable[dict[str, Any]],
    model: PoseModelSpec,
    fps: float,
    max_frames: int | None,
    progress_callback: Callable[[], None] | None = None,
) -> Iterator[dict[str, object]]:
    limited_results = islice(results, max_frames) if max_frames is not None else results
    for frame_number, result in enumerate(limited_results):
        instances = _instances_from_result(result)
        yield {
            "frame_number": frame_number,
            "timestamp_seconds": round(frame_number / fps, 6) if fps > 0 else None,
            "detections": [
                _serialize_instance(instance, model, index)
                for index, instance in enumerate(instances)
            ],
        }
        if progress_callback is not None:
            progress_callback()


def detect_skeletons(
    video_path: str | Path,
    *,
    model_key: str = DEFAULT_MODEL_KEY,
    runtime: str = "auto",
    device: str | None = None,
    bbox_threshold: float = 0.3,
    max_frames: int | None = None,
    progress_callback: Callable[[], None] | None = None,
    engine: Any | tuple[Any, Any] | None = None,
) -> list[dict[str, object]]:
    """Detect labeled skeleton points in each frame of a video.

    This experiment deliberately performs no identity tracking. Detection
    indices are local to a frame and must not be interpreted as track IDs.
    """

    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    if not 0 <= bbox_threshold <= 1:
        raise ValueError("bbox_threshold must be between 0 and 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1")

    model = get_model_spec(model_key)
    metadata = read_video_metadata(path)
    selected_runtime = resolve_runtime(runtime)
    if selected_runtime == "mmpose":
        inferencer = engine or _make_inferencer(model, device)
        results = inferencer(
            str(path),
            show=False,
            return_vis=False,
            bbox_thr=bbox_threshold,
        )
    else:
        results = _rtmlib_results(
            path,
            model,
            device,
            bbox_threshold,
            engines=engine if isinstance(engine, tuple) else None,
        )
    return list(
        _frame_records(
            results,
            model,
            float(metadata["fps"]),
            max_frames,
            progress_callback=progress_callback,
        )
    )


def load_pose_engine(
    *,
    model_key: str = DEFAULT_MODEL_KEY,
    runtime: str = "auto",
    device: str | None = None,
    bbox_threshold: float = 0.3,
) -> tuple[str, Any | tuple[Any, Any]]:
    """Load a reusable pose engine and return its resolved runtime."""

    model = get_model_spec(model_key)
    selected_runtime = resolve_runtime(runtime)
    if selected_runtime == "mmpose":
        return selected_runtime, _make_inferencer(model, device)
    return selected_runtime, _make_rtmlib_engines(
        model, device, bbox_threshold
    )


def make_detection_document(
    video_path: str | Path,
    frames: list[dict[str, object]],
    *,
    model_key: str = DEFAULT_MODEL_KEY,
    runtime: str = "auto",
) -> dict[str, object]:
    """Wrap frame results with the metadata needed to reproduce the run."""

    path = Path(video_path).expanduser().resolve()
    model = get_model_spec(model_key)
    return {
        "schema_version": "svt.skeleton_detections.v1",
        "source_video": str(path),
        "coordinate_system": {
            "units": "pixels",
            "origin": "top_left",
            "x_direction": "right",
            "y_direction": "down",
        },
        "video": read_video_metadata(path),
        "model": {**model.to_json(), "runtime": resolve_runtime(runtime)},
        "frames": frames,
    }
