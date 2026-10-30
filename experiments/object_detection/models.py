"""Reusable model and vocabulary definitions for object detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ObjectClassSpec:
    """Canonical output category and the text prompts used to detect it."""

    category: str
    prompts: tuple[str, ...]


@dataclass(frozen=True)
class ObjectModelSpec:
    """Everything needed to identify and initialize an object detector."""

    key: str
    display_name: str
    weights: str
    model_url: str
    repository_url: str
    runtime: str
    classes: tuple[ObjectClassSpec, ...]

    def prompt_vocabulary(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return detector prompts and their normalized output categories."""

        prompts: list[str] = []
        categories: list[str] = []
        for class_spec in self.classes:
            prompts.extend(class_spec.prompts)
            categories.extend([class_spec.category] * len(class_spec.prompts))
        return tuple(prompts), tuple(categories)

    def to_json(self) -> dict[str, object]:
        payload = asdict(self)
        payload["classes"] = [
            {"category": item.category, "prompts": list(item.prompts)}
            for item in self.classes
        ]
        return payload


# AGQA questions are generated from the Action Genome scene graphs. These are
# its 35 interactable categories plus person. Slash-combined dataset labels are
# represented by one canonical category and several open-vocabulary prompts.
AGQA_OBJECT_CLASSES = (
    ObjectClassSpec("person", ("person",)),
    ObjectClassSpec("bag", ("bag",)),
    ObjectClassSpec("bed", ("bed",)),
    ObjectClassSpec("blanket", ("blanket",)),
    ObjectClassSpec("book", ("book",)),
    ObjectClassSpec("box", ("box",)),
    ObjectClassSpec("broom", ("broom",)),
    ObjectClassSpec("chair", ("chair",)),
    ObjectClassSpec("closet/cabinet", ("closet", "cabinet", "cupboard")),
    ObjectClassSpec("clothes", ("clothes", "clothing")),
    ObjectClassSpec(
        "cup/glass/bottle", ("cup", "drinking glass", "bottle")
    ),
    ObjectClassSpec("dish", ("dish", "plate", "bowl")),
    ObjectClassSpec("door", ("door",)),
    ObjectClassSpec("doorknob", ("doorknob", "door handle")),
    ObjectClassSpec("doorway", ("doorway",)),
    ObjectClassSpec("floor", ("floor",)),
    ObjectClassSpec("food", ("food",)),
    ObjectClassSpec("groceries", ("groceries", "grocery bag")),
    ObjectClassSpec("laptop", ("laptop",)),
    ObjectClassSpec("light", ("light", "lamp", "light fixture")),
    ObjectClassSpec("medicine", ("medicine", "pill bottle")),
    ObjectClassSpec("mirror", ("mirror",)),
    ObjectClassSpec("paper/notebook", ("paper", "notebook", "sheet of paper")),
    ObjectClassSpec("phone/camera", ("phone", "cell phone", "camera")),
    ObjectClassSpec("picture", ("picture", "photograph", "framed picture")),
    ObjectClassSpec("pillow", ("pillow",)),
    ObjectClassSpec("refrigerator", ("refrigerator", "fridge")),
    ObjectClassSpec("sandwich", ("sandwich",)),
    ObjectClassSpec("shelf", ("shelf", "bookshelf")),
    ObjectClassSpec("shoe", ("shoe", "shoes")),
    ObjectClassSpec("sofa/couch", ("sofa", "couch")),
    ObjectClassSpec("table", ("table",)),
    ObjectClassSpec("television", ("television", "TV")),
    ObjectClassSpec("towel", ("towel",)),
    ObjectClassSpec("vacuum", ("vacuum cleaner", "vacuum")),
    ObjectClassSpec("window", ("window",)),
)

DEFAULT_MODEL_KEY = "yolov8s-worldv2"

MODELS: dict[str, ObjectModelSpec] = {
    DEFAULT_MODEL_KEY: ObjectModelSpec(
        key=DEFAULT_MODEL_KEY,
        display_name="YOLOv8-S WorldV2",
        # Ultralytics resolves this official asset name and caches it locally.
        weights="yolov8s-worldv2.pt",
        model_url="https://docs.ultralytics.com/models/yolo-world/",
        repository_url="https://github.com/AILab-CVC/YOLO-World",
        runtime="ultralytics",
        classes=AGQA_OBJECT_CLASSES,
    )
}


def get_model_spec(
    model_key: str = DEFAULT_MODEL_KEY,
    *,
    model_name: str | None = None,
    model_link: str | Path | None = None,
) -> ObjectModelSpec:
    """Resolve a registered model or a custom Ultralytics-compatible link.

    ``model_link`` may be a URL or a local checkpoint path. The AGQA prompt
    vocabulary remains reusable for custom open-vocabulary checkpoints.
    """

    try:
        model = MODELS[model_key]
    except KeyError as error:
        choices = ", ".join(sorted(MODELS))
        raise ValueError(f"Unknown model {model_key!r}. Available models: {choices}") from error

    if model_link is None and model_name is None:
        return model
    link = str(model_link) if model_link is not None else model.weights
    return replace(
        model,
        key=model_name or model.key,
        display_name=model_name or model.display_name,
        weights=link,
        model_url=link if model_link is not None else model.model_url,
    )
