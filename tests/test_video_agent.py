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
                "start_s": 0, "end_s": 5, "num_frames": 3,
                "instruction": "What happens?",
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
    assert result.video_inspections[0]["sampled_times_s"] == [0.0, 2.5, 5.0]
    assert "get_video_info" in seen_system[0]
    assert "query_svt" not in seen_system[0]
    assert result.cost["summary"]["inspector"]["images"] == 3


def test_video_only_tools_do_not_expose_svt_operations():
    tools = ToolBox(None, CostLog(), frames=FakeVideo(), verifier=object()).specs()
    assert [t["function"]["name"] for t in tools] == [
        "get_video_info", "inspect_frames", "inspect_interval",
    ]


def test_video_timestamp_errors_are_returned_to_model():
    box = ToolBox(None, CostLog(), frames=FakeVideo(),
                  verifier=ScriptedChat([]), enable_verify=True)
    out = box.call("inspect_frames", json.dumps({
        "timestamps_s": [100], "instruction": "What is visible?",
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
