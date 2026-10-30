"""Reusable model definitions for skeleton-detection experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PoseModelSpec:
    """Everything needed to identify and initialize a pose model."""

    key: str
    display_name: str
    config_name: str
    config_url: str
    checkpoint_url: str
    onnx_url: str
    detector_model: str
    detector_onnx_url: str
    dataset: str
    input_size: tuple[int, int]
    keypoint_names: tuple[str, ...]
    skeleton_edges: tuple[tuple[str, str], ...]

    def to_json(self) -> dict[str, object]:
        """Return JSON-compatible public model metadata."""

        payload = asdict(self)
        payload["input_size"] = {
            "width": self.input_size[0],
            "height": self.input_size[1],
        }
        payload["keypoint_names"] = list(self.keypoint_names)
        payload["skeleton_edges"] = [list(edge) for edge in self.skeleton_edges]
        return payload


HALPE26_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "head",
    "neck",
    "hip",
    "left_big_toe",
    "right_big_toe",
    "left_small_toe",
    "right_small_toe",
    "left_heel",
    "right_heel",
)

HALPE26_SKELETON = (
    ("left_ankle", "left_knee"),
    ("left_knee", "left_hip"),
    ("left_hip", "hip"),
    ("right_ankle", "right_knee"),
    ("right_knee", "right_hip"),
    ("right_hip", "hip"),
    ("head", "neck"),
    ("neck", "hip"),
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_eye", "right_eye"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_ear", "left_shoulder"),
    ("right_ear", "right_shoulder"),
    ("left_ankle", "left_big_toe"),
    ("left_ankle", "left_small_toe"),
    ("left_ankle", "left_heel"),
    ("right_ankle", "right_big_toe"),
    ("right_ankle", "right_small_toe"),
    ("right_ankle", "right_heel"),
)

DEFAULT_MODEL_KEY = "rtmpose-l-body26-384x288"

MODELS: dict[str, PoseModelSpec] = {
    DEFAULT_MODEL_KEY: PoseModelSpec(
        key=DEFAULT_MODEL_KEY,
        display_name="RTMPose-L Body26 384x288",
        config_name="rtmpose-l_8xb512-700e_body8-halpe26-384x288",
        config_url=(
            "https://github.com/open-mmlab/mmpose/blob/main/configs/"
            "body_2d_keypoint/rtmpose/body8/"
            "rtmpose-l_8xb512-700e_body8-halpe26-384x288.py"
        ),
        checkpoint_url=(
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
            "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-"
            "734182ce_20230605.pth"
        ),
        onnx_url=(
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
            "onnx_sdk/rtmpose-l_simcc-body7_pt-body7-halpe26_700e-"
            "384x288-734182ce_20230605.zip"
        ),
        # MMPose resolves this alias to its default RTMDet human detector.
        detector_model="human",
        detector_onnx_url=(
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
            "onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
        ),
        dataset="Halpe26",
        # MMPose config order is (width, height); the model-table name uses
        # the conventional height x width display order, 384x288.
        input_size=(288, 384),
        keypoint_names=HALPE26_KEYPOINTS,
        skeleton_edges=HALPE26_SKELETON,
    )
}


def get_model_spec(model_key: str = DEFAULT_MODEL_KEY) -> PoseModelSpec:
    """Look up a model by its stable experiment key."""

    try:
        return MODELS[model_key]
    except KeyError as error:
        choices = ", ".join(sorted(MODELS))
        raise ValueError(f"Unknown model {model_key!r}. Available models: {choices}") from error
