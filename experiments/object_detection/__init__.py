"""Open-vocabulary object-detection experiment."""

from .detector import detect_objects, make_detection_document, write_detection_output
from .models import (
    AGQA_OBJECT_CLASSES,
    DEFAULT_MODEL_KEY,
    MODELS,
    ObjectModelSpec,
    get_model_spec,
)

__all__ = [
    "AGQA_OBJECT_CLASSES",
    "DEFAULT_MODEL_KEY",
    "MODELS",
    "ObjectModelSpec",
    "detect_objects",
    "get_model_spec",
    "make_detection_document",
    "write_detection_output",
]
