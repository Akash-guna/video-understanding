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


if __name__ == "__main__":
    unittest.main()
