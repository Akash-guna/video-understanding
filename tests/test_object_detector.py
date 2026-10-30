"""Dependency-light tests for object detection metadata and serialization."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.object_detection.detector import (
    _deduplicate_alias_detections,
    _serialize_detection,
    write_detection_output,
)
from experiments.object_detection.models import (
    AGQA_OBJECT_CLASSES,
    DEFAULT_MODEL_KEY,
    get_model_spec,
)


class ObjectDetectorSerializationTest(unittest.TestCase):
    def test_registered_model_covers_action_genome_vocabulary(self) -> None:
        model = get_model_spec(DEFAULT_MODEL_KEY)
        categories = {item.category for item in AGQA_OBJECT_CLASSES}

        self.assertEqual(model.key, "yolov8s-worldv2")
        self.assertEqual(len(categories), 36)
        self.assertIn("person", categories)
        self.assertIn("doorknob", categories)
        self.assertIn("paper/notebook", categories)
        self.assertIn("github.com/AILab-CVC/YOLO-World", model.repository_url)

    def test_alias_detection_is_normalized_to_canonical_category(self) -> None:
        model = get_model_spec()
        prompts, _ = model.prompt_vocabulary()
        prompt_index = prompts.index("sheet of paper")

        detection = _serialize_detection(
            [10.1259, 20, 110, 220], 0.87654321, prompt_index, model, 3
        )

        self.assertEqual(detection["category"], "paper/notebook")
        self.assertEqual(detection["matched_prompt"], "sheet of paper")
        self.assertEqual(detection["detection_index"], 3)
        self.assertEqual(detection["bbox"], [10.126, 20.0, 110.0, 220.0])
        self.assertNotIn("track_id", detection)

    def test_jsonl_contains_metadata_then_frame_records(self) -> None:
        document = {
            "schema_version": "svt.object_detections.v1",
            "model": {"key": "test"},
            "frames": [
                {"frame_number": 0, "timestamp_seconds": 0.0, "detections": []},
                {"frame_number": 1, "timestamp_seconds": 0.04, "detections": []},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "detections.jsonl"
            write_detection_output(output, document)
            records = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(records[0]["record_type"], "metadata")
        self.assertNotIn("frames", records[0])
        self.assertEqual(records[1]["record_type"], "frame")
        self.assertEqual(records[2]["frame_number"], 1)

    def test_alias_boxes_are_deduplicated_after_category_normalization(self) -> None:
        detections = [
            {
                "detection_index": 0,
                "category": "shoe",
                "matched_prompt": "shoe",
                "bbox": [10.0, 10.0, 50.0, 50.0],
                "detection_confidence": 0.8,
            },
            {
                "detection_index": 1,
                "category": "shoe",
                "matched_prompt": "shoes",
                "bbox": [11.0, 11.0, 50.0, 50.0],
                "detection_confidence": 0.7,
            },
        ]

        result = _deduplicate_alias_detections(detections)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["matched_prompt"], "shoe")
        self.assertEqual(result[0]["detection_index"], 0)


if __name__ == "__main__":
    unittest.main()
