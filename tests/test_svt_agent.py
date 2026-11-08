import json

import numpy as np
import pytest

from svt_agent import dsl
from svt_agent.agent import run_agent
from svt_agent.demo_scene import DEMO_QUESTIONS, make_demo_scene
from svt_agent.eval_queries import main as eval_main
from svt_agent.executor import Executor, runs
from svt_agent.frames import SyntheticFrames
from svt_agent.llm import Reply, ScriptedChat, ToolCall
from svt_agent.make_demo import main as make_demo
from svt_agent.run import fake_models
from svt_agent.svt import SVT


@pytest.fixture(scope="module")
def svt():
    return make_demo_scene()


def gold(qid):
    return next(q["gold"] for q in DEMO_QUESTIONS if q["id"] == qid)


# ---------- executor ----------
def test_runs_merging():
    m = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1], bool)
    assert runs(m) == [(1, 2), (4, 4), (8, 10)]
    assert runs(m, merge_gap=2) == [(1, 4), (8, 10)]
    assert runs(m, min_len=3) == [(8, 10)]


def test_touch_count_matches_scene(svt):
    r = Executor(svt).run(gold("touch_count"))
    assert r.count == 3
    assert [(a / 10, (b + 1) / 10) for a, b in r.intervals] == [(9.0, 10.0), (12.0, 13.0), (15.0, 16.5)]


def test_kick_argmin_is_unique(svt):
    r = Executor(svt).run(gold("kick"))
    assert abs(r.frame / svt.fps - 19.5) <= 0.5 and r.value == 0


def test_distractor_has_no_events(svt):
    assert Executor(svt).run(gold("cup_touch")).count == 0


def test_bare_query_accepted_without_wrapper(svt):
    assert Executor(svt).run({"query": "count", **{k: v for k, v in gold("touch_count").items()
                                                  if k != "query"}}).count == 3


def test_query_sent_as_json_string_accepted(svt):
    # What Qwen3.5 + qwen3_coder actually sent in the first GPU smoke test.
    args = {"q": json.dumps(gold("touch_count"))}
    assert Executor(svt).run(dsl.parse_query(args)).count == 3


def test_query_param_declares_object_type(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox
    spec = next(t for t in ToolBox(svt, CostLog()).specs() if t["function"]["name"] == "query_svt")
    assert spec["function"]["parameters"]["properties"]["q"]["type"] == "object"


def test_schema_errors_are_readable():
    with pytest.raises(Exception) as e:
        dsl.parse_query({"q": {"query": "count", "condition": {"op": "lt", "value": 5}}})
    assert "signal" in str(e.value)


def test_unknown_part_message(svt):
    with pytest.raises(ValueError, match="Available"):
        Executor(svt).run({"q": {"query": "argmin", "signal": {
            "op": "distance", "a": {"entity": "person_1", "part": "left_pinky"},
            "b": {"entity": "door_1"}}}})


def test_save_load_roundtrip(svt, tmp_path):
    p = tmp_path / "s.jsonl"
    svt.save(p)
    s2 = SVT.load(p)
    assert set(s2.tracks) == set(svt.tracks)
    assert Executor(s2).run(gold("touch_count")).count == 3


# ---------- agent loop ----------
def test_end_to_end_with_fake_models(svt):
    planner, verifier = fake_models()
    res = run_agent("How many times does the person touch the door?", svt, planner,
                    verifier=verifier, frames=SyntheticFrames(svt))
    assert res.stop_reason == "answered"
    assert res.answer.startswith("3 times")
    assert len(res.verifications[0]["verdicts"]) == 3
    s = res.cost["summary"]
    assert s["verifier"]["images"] == 12 and s["planner"]["calls"] == 4


def test_bad_tool_calls_are_returned_to_model(svt):
    seen = []

    def planner(msgs, tools):
        n = sum(m["role"] == "tool" for m in msgs)
        if n:
            seen.append(json.loads(msgs[-1]["content"]))
        script = [
            [ToolCall("a", "query_svt", "{not json")],
            [ToolCall("b", "query_svt", json.dumps({"q": {"query": "count"}}))],
            [ToolCall("c", "query_svt", json.dumps({"q": {"query": "argmin", "signal": {
                "op": "speed", "a": {"entity": "person_9"}}}}))],
            [ToolCall("d", "teleport", "{}")],
        ]
        return Reply(None, script[n]) if n < len(script) else Reply("gave up")

    res = run_agent("q", svt, ScriptedChat(planner), verify=False)
    assert all("error" in s for s in seen)
    kinds = [e["kind"] for e in res.cost["tool_errors"]]
    assert kinds == ["bad_json", "schema", "execution", "unknown_tool"]
    assert "person_9" in seen[2]["error"]


def test_unparsed_tool_call_is_flagged(svt):
    res = run_agent("q", svt, ScriptedChat([Reply('<tool_call>{"name": "query_svt"}</tool_call>')]),
                    verify=False)
    assert res.stop_reason == "unparsed_tool_call"


def test_tool_specs_are_json_serializable(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox
    specs = ToolBox(svt, CostLog(), frames=SyntheticFrames(svt), verifier=object()).specs()
    assert [s["function"]["name"] for s in specs] == [
        "list_entities", "query_svt", "get_video_info", "inspect_frames",
        "inspect_interval", "verify",
    ]
    json.dumps(specs)


# ---------- eval ----------
def test_oracle_eval_scores_perfect(tmp_path):
    make_demo(tmp_path / "data")
    s = eval_main(["--devset", str(tmp_path / "data/demo_devset.jsonl"), "--model", "oracle",
                   "--out", str(tmp_path / "res")])
    assert s["score"] == 1.0 and s["exec_rate"] == 1.0
    assert (tmp_path / "res/grid.csv").exists()
