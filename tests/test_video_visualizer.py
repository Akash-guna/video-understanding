"""Tests for loading and combining generic annotation sources."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from utils.video_visualizer import _load_annotation_sources


class VideoVisualizerInputTest(unittest.TestCase):
    def test_loads_json_and_jsonl_as_two_overlay_sources(self) -> None:
        skeleton_document = {
            "schema_version": "svt.skeleton_detections.v1",
            "model": {"skeleton_edges": [["neck", "hip"]]},
            "frames": [{"frame_number": 0, "detections": []}],
        }
        metadata = {
            "record_type": "metadata",
            "schema_version": "svt.object_detections.v1",
            "model": {"key": "test"},
        }
        frame = {"record_type": "frame", "frame_number": 0, "detections": []}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            skeleton_path = root / "skeletons.json"
            objects_path = root / "objects.jsonl"
            skeleton_path.write_text(json.dumps(skeleton_document), encoding="utf-8")
            objects_path.write_text(
                json.dumps(metadata) + "\n" + json.dumps(frame) + "\n",
                encoding="utf-8",
            )

            sources = _load_annotation_sources([skeleton_path, objects_path])

        self.assertEqual([label for label, _ in sources], ["skeletons", "objects"])
        self.assertEqual(sources[0][1]["frames"][0]["frame_number"], 0)
        self.assertEqual(sources[1][1]["frames"][0]["frame_number"], 0)
        self.assertEqual(sources[1][1]["schema_version"], "svt.object_detections.v1")

    def test_frame_list_remains_one_annotation_source(self) -> None:
        frames = [{"frame_number": 0, "detections": []}]
        sources = _load_annotation_sources(frames)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0][1]["frames"], frames)

    def test_loads_trackerless_frame_detection_svt(self) -> None:
        metadata = {
            "_meta": {
                "schema_version": "svt.frame_detections.v1",
                "fps": 30,
                "width": 640,
                "height": 360,
                "n_frames": 3,
                "tracked": False,
                "pose_model": "rtmpose-l-body26-384x288",
            }
        }
        records = [
            {
                "frame": 0,
                "cls": "book",
                "box": [10, 20, 30, 40],
                "score": 0.8,
                "detection_id": 0,
            },
            {
                "frame": 0,
                "cls": "person",
                "box": [50, 60, 150, 300],
                "score": 0.9,
                "kp": {"right_wrist": [90, 120, 0.95]},
                "detection_id": 1,
            },
            {
                "frame": 2,
                "cls": "chair",
                "box": [1, 2, 100, 200],
                "detection_id": 0,
            },
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.svt.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in [metadata, *records]) + "\n",
                encoding="utf-8",
            )
            sources = _load_annotation_sources(path)

        document = sources[0][1]
        self.assertEqual(document["schema_version"], "svt.frame_detections.v1")
        self.assertEqual(
            [frame["frame_number"] for frame in document["frames"]], [0, 2]
        )
        self.assertEqual(len(document["frames"][0]["detections"]), 2)
        book = document["frames"][0]["detections"][0]
        person = document["frames"][0]["detections"][1]
        self.assertEqual(book["category"], "book")
        self.assertEqual(book["bbox"], [10, 20, 30, 40])
        self.assertEqual(book["detection_confidence"], 0.8)
        self.assertEqual(
            person["keypoints"],
            [{"label": "right_wrist", "x": 90, "y": 120, "confidence": 0.95}],
        )
        self.assertIn(["right_elbow", "right_wrist"], document["model"]["skeleton_edges"])


if __name__ == "__main__":
    unittest.main()
