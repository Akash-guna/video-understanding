"""Dependency-free tests for the skeleton experiment's data conversion."""

from __future__ import annotations

import unittest

from experiments.skeleton_detector.detector import _frame_records
from experiments.skeleton_detector.models import DEFAULT_MODEL_KEY, get_model_spec


class SkeletonDetectorSerializationTest(unittest.TestCase):
    def test_registered_model_has_reusable_official_metadata(self) -> None:
        model = get_model_spec(DEFAULT_MODEL_KEY)

        self.assertEqual(model.key, "rtmpose-l-body26-384x288")
        self.assertEqual(len(model.keypoint_names), 26)
        self.assertIn("github.com/open-mmlab/mmpose", model.config_url)
        self.assertIn("download.openmmlab.com", model.checkpoint_url)
        self.assertIn("onnx_sdk", model.onnx_url)
        self.assertEqual(model.to_json()["input_size"], {"width": 288, "height": 384})

    def test_mmpose_result_becomes_labeled_frame_json(self) -> None:
        model = get_model_spec()
        result = {
            "predictions": [
                [
                    {
                        "bbox": [[10.0, 20.0, 110.0, 220.0]],
                        "bbox_scores": [0.95],
                        "keypoints": [
                            [[float(index), float(index + 1)] for index in range(26)]
                        ],
                        "keypoint_scores": [[0.8] * 26],
                    }
                ]
            ]
        }

        frames = list(_frame_records([result], model, fps=25.0, max_frames=None))

        self.assertEqual(frames[0]["frame_number"], 0)
        self.assertEqual(frames[0]["timestamp_seconds"], 0.0)
        detection = frames[0]["detections"][0]
        self.assertEqual(detection["category"], "person")
        self.assertEqual(detection["bbox"], [10.0, 20.0, 110.0, 220.0])
        self.assertEqual(detection["detection_confidence"], 0.95)
        self.assertEqual(detection["keypoints"][9]["label"], "left_wrist")
        self.assertEqual(detection["keypoints"][9]["x"], 9.0)


if __name__ == "__main__":
    unittest.main()
