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
    assert "query" in spec["function"]["parameters"]["properties"]


def test_schema_errors_are_readable():
    with pytest.raises(Exception) as e:
        dsl.parse_query({"q": {"query": "count", "condition": {"op": "lt", "value": 5}}})
    assert "signal" in str(e.value)


@pytest.mark.parametrize("args, says", [
    # Queries Qwen3.5-4B sent in a tracked-mode GPU smoke test, with no "op" anywhere.
    ({"query": "first", "condition": {"and": [
        {"signal": "person_1.right_wrist.in_region", "in_region": True}]}},
     'condition is missing "op"'),
    ({"query": "argmin", "signal": {"entity": "person_1.right_ankle", "distance_to": "ball_1"}},
     'signal is missing "op"'),
    ({"query": "first", "condition": {"op": "near"}}, "condition has unknown op 'near'"),
])
def test_compact_errors_show_the_expected_shape(args, says):
    with pytest.raises(ValueError) as error:
        dsl.parse_compact_query(args)
    message = str(error.value)
    assert says in message and '"op":' in message and "e.g." in message


@pytest.mark.parametrize("bad", [
    # From the qwen35-4b AGQA run: signals placed where a condition belongs.
    {"op": "distance", "a": "person", "b": "television"},
    {"op": "distance", "signal": {"op": "distance", "a": "person.right_wrist", "b": "book"},
     "value": 0.5},
    {"op": "in_region", "a": "person", "region": [0, 0, 1, 1]},
])
def test_signal_used_as_condition_says_how_to_wrap_it(bad):
    query = {"query": "when", "condition": {"op": "and", "args": [
        {"op": "present", "entity": "person"}, bad]}}
    with pytest.raises(ValueError, match=f"'{bad['op']}' is a signal, not a condition") as e:
        dsl.parse_compact_query(query)
    assert '{"op":"lt","value":0.1,"signal":{"op":"' + bad["op"] in str(e.value)


def test_condition_string_with_trailing_text_is_accepted():
    condition = {"op": "present", "entity": "door_1"}
    query = dsl.parse_compact_query({"query": "when", "condition": json.dumps(condition) + "}"})
    assert query == dsl.parse_compact_query({"query": "when", "condition": condition})


def test_condition_string_that_is_not_json_says_so():
    with pytest.raises(ValueError, match="string that is not valid JSON.*not a string"):
        dsl.parse_compact_query({"query": "when", "condition": '{"op": "present", entity'})


def test_unknown_class_points_to_the_video_tools(tmp_path):
    path = tmp_path / "trackerless.svt.jsonl"
    path.write_text(
        json.dumps({"_meta": {"fps": 1, "width": 20, "height": 20, "n_frames": 1}})
        + "\n" + json.dumps({"frame": 0, "cls": "person", "box": [0, 0, 10, 10]}) + "\n"
    )
    with pytest.raises(KeyError, match="no 'television' in this video.*video tools"):
        Executor(SVT.load(path)).run({"query": "when", "condition": {
            "op": "present", "a": {"entity": "television"}}})


def test_class_prompt_states_distance_units_and_omits_speed():
    from svt_agent.prompts import planner_system

    prompt = planner_system("fewshot", svt_mode="class")
    assert "distance is in pixels" in prompt and '"normalize":"person_height"' in prompt
    assert "speed" not in prompt


def test_compact_condition_sent_as_json_string_is_accepted(svt):
    condition = {"op": "lt", "value": 0.1, "signal": {
        "op": "distance", "a": "person_1.right_wrist", "b": "door_1"}}
    query = dsl.parse_compact_query({"query": "count", "condition": json.dumps(condition)})
    assert query == dsl.parse_compact_query({"query": "count", "condition": condition})


def test_tracked_prompt_spells_out_the_query_grammar():
    from svt_agent.prompts import planner_system

    prompt = planner_system("fewshot", svt_mode="tracked")
    for shape in ('{"op":"distance","a":"person_1.right_wrist"', '{"op":"speed"',
                  '{"op":"present","entity":', '{"query":"argmin"|"argmax","signal":SIGNAL}'):
        assert shape in prompt
    assert '"op":"speed"' not in planner_system("fewshot", svt_mode="class")


def test_unknown_part_message(svt):
    with pytest.raises(ValueError, match="Available"):
        Executor(svt).run({"q": {"query": "argmin", "signal": {
            "op": "distance", "a": {"entity": "person_1", "part": "left_pinky"},
            "b": {"entity": "door_1"}}}})


def test_save_load_roundtrip(svt, tmp_path):
    p = tmp_path / "s.jsonl"
    svt.save(p)
    s2 = SVT.load(p, mode="tracked")
    assert set(s2.tracks) == set(svt.tracks)
    assert Executor(s2).run(gold("touch_count")).count == 3


def test_trackerless_class_mode_uses_all_frame_local_detections(tmp_path):
    path = tmp_path / "trackerless.svt.jsonl"
    records = [
        {"_meta": {"fps": 1, "width": 200, "height": 100, "n_frames": 3,
                   "tracked": False, "video": None}},
        {"frame": 0, "detection_id": 0, "cls": "person", "box": [0, 0, 10, 20],
         "kp": {"right_wrist": [9, 10, 0.9]}},
        {"frame": 0, "detection_id": 1, "cls": "person", "box": [80, 0, 100, 20],
         "kp": {"right_wrist": [99, 10, 0.9]}},
        {"frame": 0, "detection_id": 2, "cls": "bag", "box": [105, 0, 115, 20]},
        {"frame": 1, "detection_id": 0, "cls": "person", "box": [0, 0, 10, 20],
         "kp": {"right_wrist": [9, 10, 0.9]}},
        {"frame": 1, "detection_id": 1, "cls": "bag", "box": [50, 0, 60, 20]},
    ]
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")

    trackerless = SVT.load(path)  # class is the default mode
    assert trackerless.mode == "class"
    assert set(trackerless.classes) == {"person", "bag"}
    person = next(item for item in trackerless.list_entities() if item["class"] == "person")
    assert person["selector"] == "any" and person["max_instances_per_frame"] == 2

    nearest = Executor(trackerless).run({"query": "argmin", "signal": {
        "op": "distance", "a": {"entity": "person", "part": "right_wrist"},
        "b": {"entity": "bag"}}})
    assert nearest.frame == 0 and nearest.value == 6

    present = Executor(trackerless).run({"query": "when", "condition": {
        "op": "present", "a": {"entity": "bag"}}})
    assert present.intervals == [(0, 1)]

    related = Executor(trackerless).relate(
        {"entity": "person", "part": ".*_wrist"}, ".*", max_at=1,
    ).to_compact_json()
    assert related["matches"][0]["class"] == "bag"
    assert related["matches"][0]["at"] == [[0.0, 0.083]]
    assert related["more"] is True


def test_trackerless_mode_rejects_speed(tmp_path):
    path = tmp_path / "trackerless.svt.jsonl"
    path.write_text(
        json.dumps({"_meta": {"fps": 1, "width": 20, "height": 20, "n_frames": 1}})
        + "\n" + json.dumps({"frame": 0, "cls": "person", "box": [0, 0, 10, 10]}) + "\n"
    )
    trackerless = SVT.load(path)
    with pytest.raises(ValueError, match="speed is unavailable in class mode"):
        Executor(trackerless).run({"query": "argmax", "signal": {
            "op": "speed", "a": {"entity": "person"}}})


def test_trackerless_file_requires_explicit_tracked_mode_for_tracks(tmp_path):
    path = tmp_path / "trackerless.svt.jsonl"
    path.write_text(
        json.dumps({"_meta": {"fps": 1, "width": 20, "height": 20, "n_frames": 1}})
        + "\n" + json.dumps({"frame": 0, "cls": "person", "box": [0, 0, 10, 10]}) + "\n"
    )
    with pytest.raises(ValueError, match="requires track_id"):
        SVT.load(path, mode="tracked")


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
    assert s["verifier"]["cropped_images"] == 12
    assert s["verifier"]["image_pixels_sent"] > 0


def test_verify_uses_full_frames_when_crops_are_disabled(svt):
    planner, verifier = fake_models()
    result = run_agent(
        "How many times does the person touch the door?", svt, planner,
        verifier=verifier, frames=SyntheticFrames(svt), allow_crops=False,
    )
    summary = result.cost["summary"]["verifier"]
    assert summary["images"] == 12
    assert summary["full_frame_images"] == 12
    assert summary["cropped_images"] == 0


def test_inspect_frames_can_crop_to_svt_entities(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox

    cost = CostLog()
    vision = ScriptedChat([Reply(json.dumps({
        "observation": "The person is visible.",
        "relevant_times_s": [0.0],
        "confidence": 1.0,
    }))], model="fake-vision")
    box = ToolBox(svt, cost, frames=SyntheticFrames(svt), verifier=vision)
    out = box.call("inspect_frames", json.dumps({
        "at": [0.0],
        "ask": "What is the person doing?",
        "crop": {"entities": ["person_1"], "padding": 0.2},
    }))

    assert out["crops"][0]["ratio"] < 1
    assert cost.summary()["inspector"]["cropped_images"] == 1


def test_bad_tool_calls_are_returned_to_model(svt):
    seen = []

    def planner(msgs, tools):
        n = sum(m["role"] == "tool" for m in msgs)
        if n:
            seen.append(json.loads(msgs[-1]["content"]))
        script = [
            [ToolCall("a", "query_svt", "{not json")],
            [ToolCall("b", "query_svt", json.dumps({"query": "count"}))],
            [ToolCall("c", "query_svt", json.dumps({"query": "argmin", "signal": {
                "op": "speed", "a": "person_9"}}))],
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


def test_submit_answer_is_terminal_and_canonical(svt):
    seen_tools = []

    def planner(messages, tools):
        seen_tools.extend(tool["function"]["name"] for tool in tools)
        return Reply(None, [ToolCall(
            "answer-1", "submit_answer", json.dumps({"answer": "Bag"})
        )])

    result = run_agent(
        "What did they take?", svt, ScriptedChat(planner), verify=False,
        answer_choices=["bag", "shoe"],
    )
    assert result.answer == "bag"
    assert result.raw_answer == "Bag"
    assert result.stop_reason == "answered"
    assert result.steps == 1
    assert "submit_answer" in seen_tools


def test_plain_text_answer_is_rejected_when_choices_are_required(svt):
    result = run_agent(
        "What did they take?", svt, ScriptedChat([
            Reply("The person took a bag."),
            Reply("Still a bag."), Reply("A bag."),  # ignores the final turn and its retry
        ]),
        verify=False, answer_choices=["bag", "shoe"], max_steps=1,
    )
    assert result.answer is None
    assert result.raw_answer == "A bag."
    assert result.stop_reason == "missing_submit_answer"


def _query_forever(answer_reply):
    """A planner that keeps querying until only submit_answer is offered."""

    offered = []

    def planner(messages, tools):
        names = [t["function"]["name"] for t in tools or []]
        offered.append(names)
        if names and names != ["submit_answer"] or (not names and len(offered) < 3):
            return Reply(None, [ToolCall(f"q{len(offered)}", "list_entities", "{}")])
        return answer_reply
    return planner, offered


def test_runs_out_of_steps_get_a_final_submit_turn(svt):
    planner, offered = _query_forever(Reply(None, [ToolCall(
        "final", "submit_answer", json.dumps({"answer": "shoe"}))]))
    result = run_agent("What did they take?", svt, ScriptedChat(planner), verify=False,
                       answer_choices=["bag", "shoe"], max_steps=3)
    assert offered[-1] == ["submit_answer"] and len(offered) == 4
    assert result.answer == "shoe" and result.stop_reason == "forced_answer"
    assert result.steps == 3
    assert "at most 3 replies with tool calls" in result.messages[0]["content"]
    assert "no steps left" in result.messages[-3]["content"]


def test_final_turn_without_a_valid_label_stays_unanswered(svt):
    planner, _ = _query_forever(Reply(None, [ToolCall(
        "final", "submit_answer", json.dumps({"answer": "lamp"}))]))
    result = run_agent("q", svt, ScriptedChat(planner), verify=False,
                       answer_choices=["bag", "shoe"], max_steps=2)
    assert result.answer is None and result.stop_reason == "max_steps"
    assert result.cost["tool_errors"][-1]["kind"] == "invalid_answer"


def test_free_text_runs_get_a_final_plain_answer(svt):
    planner, offered = _query_forever(Reply("a ball"))
    result = run_agent("q", svt, ScriptedChat(planner), verify=False, max_steps=2)
    assert offered[-1] == [] and result.answer == "a ball"
    assert result.stop_reason == "forced_answer"


def test_tool_results_count_down_the_steps(svt):
    planner, _ = _query_forever(Reply(None, [ToolCall(
        "final", "submit_answer", json.dumps({"answer": "bag"}))]))
    result = run_agent("q", svt, ScriptedChat(planner), verify=False,
                       answer_choices=["bag", "shoe"], max_steps=3)
    left = [json.loads(m["content"]).get("steps_left") for m in result.messages
            if m["role"] == "tool"]
    assert left[:3] == [2, 1, 0]


def test_invalid_forced_label_gets_one_retry(svt):
    replies = iter(["lamp", "shoe"])

    def answer(messages, tools):
        if [t["function"]["name"] for t in tools or []] == ["submit_answer"]:
            return Reply(None, [ToolCall("f", "submit_answer",
                                         json.dumps({"answer": next(replies)}))])
        return Reply(None, [ToolCall("q", "list_entities", "{}")])

    result = run_agent("q", svt, ScriptedChat(answer), verify=False,
                       answer_choices=["bag", "shoe"], max_steps=2)
    assert result.answer == "shoe" and result.stop_reason == "forced_answer"
    assert any("Not accepted" in str(m.get("content")) for m in result.messages)


def test_empty_svt_result_says_to_look_instead(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox

    box = ToolBox(svt, CostLog())
    never = {"query": "when", "condition": {"op": "lt", "value": -1, "signal": {
        "op": "distance", "a": "person_1.right_wrist", "b": "door_1"}}}
    out = box.call("query_svt", json.dumps(never))
    assert out["at"] == [] and "inspect frames" in out["note"]
    hit = dsl.compact_from_internal(gold("touch_count"))
    assert "note" not in box.call("query_svt", json.dumps(hit))


def test_answering_within_budget_has_no_extra_turn(svt):
    calls = []

    def planner(messages, tools):
        calls.append(1)
        return Reply(None, [ToolCall("a", "submit_answer", json.dumps({"answer": "bag"}))])

    result = run_agent("q", svt, ScriptedChat(planner), verify=False,
                       answer_choices=["bag", "shoe"], max_steps=3)
    assert len(calls) == 1 and result.stop_reason == "answered"


def test_plain_text_answer_gets_one_structured_retry(svt):
    result = run_agent(
        "What did they take?", svt, ScriptedChat([
            Reply("The person took a bag."),
            Reply(None, [ToolCall(
                "answer-2", "submit_answer", json.dumps({"answer": "bag"})
            )]),
        ]), verify=False, answer_choices=["bag", "shoe"], max_steps=2,
    )
    assert result.answer == "bag"
    assert result.stop_reason == "answered"
    assert result.steps == 2


def test_tool_specs_are_json_serializable(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox
    specs = ToolBox(svt, CostLog(), frames=SyntheticFrames(svt), verifier=object()).specs()
    assert [s["function"]["name"] for s in specs] == [
        "list_entities", "query_svt", "get_video_info", "inspect_frames",
        "inspect_interval", "verify",
    ]
    json.dumps(specs)


def test_svt_calls_are_counted(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox

    cost = CostLog()
    box = ToolBox(svt, cost, enable_verify=False)
    box.call("list_entities", "{}")
    box.call("query_svt", json.dumps({
        "query": "count",
        "condition": {"op": "present", "entity": "person_1"},
    }))
    assert cost.summary()["svt_calls"] == 2


def test_svt_tools_remain_after_image_budget_is_exhausted(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox

    box = ToolBox(
        svt, CostLog(), frames=SyntheticFrames(svt), verifier=object(),
        max_images_sent=0,
    )
    names = [tool["function"]["name"] for tool in box.specs()]
    assert "list_entities" in names
    assert "query_svt" in names
    assert "get_video_info" in names
    assert "inspect_frames" not in names
    assert "inspect_interval" not in names
    assert "verify" not in names


def test_system_prompt_can_be_overridden(svt):
    seen = []

    def planner(messages, tools):
        seen.append(messages[0]["content"])
        return Reply("done")

    run_agent("q", svt, ScriptedChat(planner), verify=False, system_prompt="custom prompt")
    # Runtime limits are appended to any prompt, since the model must know them.
    assert seen[0].startswith("custom prompt\n\n") and "at most 8 replies" in seen[0]


def test_bundled_system_prompt_matches_default_hybrid_prompt():
    from pathlib import Path
    from svt_agent.prompts import planner_system

    bundled = (Path(__file__).parents[1] / "svt_agent/system_prompt.txt").read_text().strip()
    assert bundled == planner_system(
        "fewshot", verify=True, has_svt=True, has_video=True, svt_mode="class"
    )


def test_compact_query_tool_output(svt):
    from svt_agent.llm import CostLog
    from svt_agent.tools import ToolBox
    box = ToolBox(svt, CostLog(), enable_verify=False)
    out = box.call("query_svt", json.dumps({
        "query": "count",
        "condition": {"op": "lt", "value": 5, "signal": {
            "op": "distance", "a": "person_1.right_wrist", "b": "door_1"}},
    }))
    assert out["id"] == "r1" and out["count"] == 3
    assert set(out) == {"id", "more", "at", "count"}


# ---------- eval ----------
def test_oracle_eval_scores_perfect(tmp_path):
    make_demo(tmp_path / "data")
    s = eval_main(["--devset", str(tmp_path / "data/demo_devset.jsonl"), "--model", "oracle",
                   "--svt-mode", "tracked", "--out", str(tmp_path / "res")])
    assert s["score"] == 1.0 and s["exec_rate"] == 1.0
    assert (tmp_path / "res/grid.csv").exists()
