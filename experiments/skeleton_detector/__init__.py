"""RTMPose skeleton-detection experiment."""

from .detector import detect_skeletons, make_detection_document
from .models import DEFAULT_MODEL_KEY, MODELS, PoseModelSpec, get_model_spec

__all__ = [
    "DEFAULT_MODEL_KEY",
    "MODELS",
    "PoseModelSpec",
    "detect_skeletons",
    "get_model_spec",
    "make_detection_document",
]
