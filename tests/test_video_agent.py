import json

import pytest
from PIL import Image

from svt_agent.agent import run_agent
from svt_agent.frames import VideoFrames, VideoInfo, frames_at_times
from svt_agent.llm import CostLog, Reply, ScriptedChat, ToolCall
from svt_agent.tools import ToolBox


class FakeVideo:
    def info(self):
        return VideoInfo(fps=2, width=64, height=48, n_frames=20)

    def get(self, frame):
        if not 0 <= frame < 20:
            raise IndexError(frame)
        return Image.new("RGB", (64, 48), (frame * 10 % 255, 20, 30))


def test_video_only_agent_inspects_without_svt():
    seen_system = []

    def planner(msgs, tools):
        seen_system.append(msgs[0]["content"])
        n_tool = sum(m["role"] == "tool" for m in msgs)
        if n_tool == 0:
            return Reply(None, [ToolCall("i1", "get_video_info", "{}")])
        if n_tool == 1:
            return Reply(None, [ToolCall("i2", "inspect_interval", json.dumps({
                "range": [0, 5], "n": 3, "ask": "What happens?",
            }))])
        return Reply("A person enters the room.")

    vision = ScriptedChat([Reply(json.dumps({
        "observation": "A person enters the room.",
        "relevant_times_s": [2.5],
        "confidence": 0.9,
    }))], model="fake-vision")
    result = run_agent("What happens?", None, ScriptedChat(planner),
                       verifier=vision, frames=FakeVideo())

    assert result.stop_reason == "answered"
    assert result.answer == "A person enters the room."
    assert len(result.video_inspections) == 1
    assert result.video_inspections[0]["sampled_at"] == [0.0, 2.5, 5.0]
    assert "get_video_info" in seen_system[0]
    assert "query_svt" not in seen_system[0]
    assert result.cost["summary"]["inspector"]["images"] == 3
    assert result.cost["summary"]["inspector"]["full_frame_images"] == 3
    assert result.cost["summary"]["inspector"]["cropped_images"] == 0
    assert result.cost["summary"]["inspector"]["image_pixels_sent"] == 3 * 64 * 48


def test_video_only_explicit_crop_and_pixel_metrics():
    cost = CostLog()
    vision = ScriptedChat([Reply(json.dumps({
        "observation": "A small object.",
        "relevant_times_s": [1.0],
        "confidence": 0.8,
    }))], model="fake-vision")
    box = ToolBox(None, cost, frames=FakeVideo(), verifier=vision)
    out = box.call("inspect_frames", json.dumps({
        "at": [1.0],
        "ask": "What is visible?",
        "crop": {"box": [0.25, 0.25, 0.75, 0.75], "normalized": True},
    }))

    assert out["crops"] == [{"at": 1.0, "box": [16, 12, 48, 36], "ratio": 0.25}]
    summary = cost.summary()["inspector"]
    assert summary["images"] == 1
    assert summary["full_frame_images"] == 0
    assert summary["cropped_images"] == 1
    assert summary["image_pixels_sent"] == 32 * 24


def test_video_only_tools_do_not_expose_svt_operations():
    tools = ToolBox(None, CostLog(), frames=FakeVideo(), verifier=object()).specs()
    assert [t["function"]["name"] for t in tools] == [
        "get_video_info", "inspect_frames", "inspect_interval",
    ]


def test_hard_image_budget_truncates_requests_and_removes_visual_tools():
    cost = CostLog()
    observation = json.dumps({
        "observation": "Evidence.", "relevant_times_s": [], "confidence": 0.5,
    })
    vision = ScriptedChat([Reply(observation), Reply(observation)])
    box = ToolBox(
        None, cost, frames=FakeVideo(), verifier=vision, max_images_sent=3
    )

    first = box.call("inspect_frames", json.dumps({
        "at": [0, 1], "ask": "First look",
    }))
    assert first["image_budget"] == {
        "used": 2, "remaining": 1, "limit": 3, "exhausted": False,
    }

    second = box.call("inspect_interval", json.dumps({
        "range": [0, 5], "n": 4, "ask": "Second look",
    }))
    assert second["truncated_to_budget"] is True
    assert second["image_budget"] == {
        "used": 3, "remaining": 0, "limit": 3, "exhausted": True,
    }
    assert cost.summary()["inspector"]["images"] == 3
    assert [tool["function"]["name"] for tool in box.specs()] == ["get_video_info"]

    exhausted = box.call("inspect_frames", json.dumps({
        "at": [2], "ask": "One more",
    }))
    assert exhausted["image_budget"]["exhausted"] is True
    assert "Continue reasoning" in exhausted["error"]
    assert cost.summary()["inspector"]["images"] == 3


def test_no_crops_removes_schema_and_rejects_crop_arguments():
    vision = ScriptedChat([Reply(json.dumps({
        "observation": "A full frame.", "relevant_times_s": [1.0], "confidence": 1.0,
    }))])
    box = ToolBox(
        None, CostLog(), frames=FakeVideo(), verifier=vision, enable_crops=False
    )
    specs = {tool["function"]["name"]: tool for tool in box.specs()}
    properties = specs["inspect_frames"]["function"]["parameters"]["properties"]
    assert "crop" not in properties

    rejected = box.call("inspect_frames", json.dumps({
        "at": [1.0], "ask": "What is visible?",
        "crop": {"box": [0, 0, 1, 1], "normalized": True},
    }))
    assert rejected["error"] == "cropping is disabled for this run"


def test_no_crops_sends_full_frames_only():
    cost = CostLog()
    vision = ScriptedChat([Reply(json.dumps({
        "observation": "A full frame.", "relevant_times_s": [1.0], "confidence": 1.0,
    }))])
    box = ToolBox(
        None, cost, frames=FakeVideo(), verifier=vision, enable_crops=False
    )
    box.call("inspect_frames", json.dumps({
        "at": [1.0], "ask": "What is visible?",
    }))
    summary = cost.summary()["inspector"]
    assert summary["full_frame_images"] == 1
    assert summary["cropped_images"] == 0


def test_video_timestamp_errors_are_returned_to_model():
    box = ToolBox(None, CostLog(), frames=FakeVideo(),
                  verifier=ScriptedChat([]), enable_verify=True)
    out = box.call("inspect_frames", json.dumps({
        "at": [100], "ask": "What is visible?",
    }))
    assert "error" in out and "outside video duration" in out["error"]


def test_agent_requires_svt_or_video_tools():
    with pytest.raises(ValueError, match="needs an SVT or enabled video"):
        run_agent("question", None, ScriptedChat([Reply("answer")]), verify=False)


def test_real_video_metadata_and_timestamp_access(tmp_path):
    import av

    path = tmp_path / "tiny.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(6):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 48), (i * 30, 10, 20)))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    video = VideoFrames(str(path))
    assert video.info().fps == 2
    assert video.info().n_frames == 6
    sampled = frames_at_times(video, [0, 1, 2])
    assert [x.frame for x in sampled] == [0, 2, 4]
    assert all(x.image.size == (64, 48) for x in sampled)
