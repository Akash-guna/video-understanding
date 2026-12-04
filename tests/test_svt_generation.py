from __future__ import annotations

import json

from experiments.svt_generation.pipeline import (
    SCHEMA_VERSION,
    generate_svt,
    is_complete_svt,
    merge_detections,
)


def test_merge_is_frame_local_and_prefers_pose_person():
    objects = [{
        "frame_number": 4,
        "detections": [
            {"category": "person", "bbox": [0, 0, 20, 40], "detection_confidence": 0.8},
            {"category": "book", "bbox": [30, 10, 40, 20], "detection_confidence": 0.7,
             "matched_prompt": "book"},
            {"category": "book", "bbox": [50, 10, 60, 20], "detection_confidence": 0.6,
             "matched_prompt": "book"},
        ],
    }]
    poses = [{
        "frame_number": 4,
        "detections": [{
            "category": "person",
            "bbox": [1, 1, 21, 41],
            "pose_confidence": 0.9,
            "keypoints": [
                {"label": "right_wrist", "x": 10, "y": 12, "confidence": 0.95}
            ],
        }],
    }]

    rows = merge_detections(objects, poses)

    assert [row["cls"] for row in rows] == ["book", "book", "person"]
    assert [row["detection_id"] for row in rows] == [0, 1, 2]
    assert rows[2]["kp"]["right_wrist"] == [10.0, 12.0, 0.95]
    assert all("track_id" not in row for row in rows)


def test_generation_is_atomic_and_completed_output_is_resumable(tmp_path):
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"not decoded by this unit test")
    output = tmp_path / "svt" / "sample.svt.jsonl"

    def objects(_video, *, max_frames, progress_callback):
        assert max_frames == 1
        progress_callback()
        return [{"frame_number": 0, "detections": [
            {"category": "chair", "bbox": [1, 2, 30, 40], "detection_confidence": 0.8}
        ]}]

    ticks = []
    summary = generate_svt(
        video,
        output,
        object_detector=objects,
        pose_detector=None,
        video_metadata={"fps": 25, "width": 640, "height": 480, "frame_count": 10},
        object_model="test-object-model",
        pose_model=None,
        pose_runtime=None,
        max_frames=1,
        object_progress=lambda: ticks.append(1),
    )

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert summary["detections"] == 1
    assert ticks == [1]
    assert records[0]["_meta"]["schema_version"] == SCHEMA_VERSION
    assert records[0]["_meta"]["tracked"] is False
    assert records[0]["_meta"]["complete"] is True
    assert records[1]["cls"] == "chair"
    assert is_complete_svt(output)
    assert not list(output.parent.glob("*.part"))


def test_incomplete_or_old_output_is_not_a_resume_checkpoint(tmp_path):
    path = tmp_path / "partial.jsonl"
    path.write_text('{"_meta":{"schema_version":"svt.frame_detections.v1","complete":false}}\n')
    assert not is_complete_svt(path)

    path.write_text('{"_meta":{"schema_version":"old","tracked":false,"complete":true}}\n')
    assert not is_complete_svt(path)


def test_video_list_resolves_ids_and_names_and_reports_missing(tmp_path):
    import pytest

    from experiments.svt_generation.run import videos_from_list

    videos = tmp_path / "videos"
    videos.mkdir()
    for name in ("AAAAA", "BBBBB", "CCCCC"):
        (videos / f"{name}.mp4").write_bytes(b"")
    listing = tmp_path / "list.txt"
    listing.write_text("# comment\nBBBBB\nAAAAA.mp4\n\nBBBBB\n")
    root, found = videos_from_list(videos, listing, "*.mp4")
    assert root == videos.resolve()
    assert [path.name for path in found] == ["AAAAA.mp4", "BBBBB.mp4"]

    listing.write_text("AAAAA\nZZZZZ\n")
    with pytest.raises(FileNotFoundError, match="1 listed videos are missing"):
        videos_from_list(videos, listing, "*.mp4")


def test_shards_are_disjoint_and_cover_every_video(tmp_path):
    import pytest

    from experiments.svt_generation.run import select_shard

    videos = [tmp_path / f"{index:02d}.mp4" for index in range(10)]
    shards = [select_shard(videos, index, 3) for index in range(3)]
    assert sorted(path for shard in shards for path in shard) == videos
    assert sum(len(shard) for shard in shards) == len(videos)
    assert select_shard(videos[:2], 2, 3) == []
    with pytest.raises(ValueError):
        select_shard(videos, 3, 3)


def test_empty_shard_exits_cleanly(tmp_path, capsys):
    from experiments.svt_generation.run import main

    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "ONLY1.mp4").write_bytes(b"")
    code = main([str(videos), "--output-dir", str(tmp_path / "svt"),
                 "--shard-index", "1", "--num-shards", "2"])
    assert code == 0
    assert "empty" in capsys.readouterr().out
