"""The run analyzer, on a run folder built by the real agent loop with scripted models."""
import json

import pytest

from svt_agent import analyze_agqa as az
from svt_agent import dsl
from svt_agent.agent import run_agent
from svt_agent.demo_scene import DEMO_QUESTIONS, make_demo_scene
from svt_agent.eval_agqa import compact_metrics, paired_record
from svt_agent.frames import SyntheticFrames
from svt_agent.llm import Reply, ScriptedChat, ToolCall

TOUCHES = dsl.compact_from_internal(
    next(q["gold"] for q in DEMO_QUESTIONS if q["id"] == "touch_count"))  # at 9-10, 12-13, 15-16.5 s
BAD_QUERY = {"query": "when", "condition": {"op": "distance", "a": "person_1", "b": "door_1"}}
CHOICES = ["door", "ball"]


def _call(name, args, i):
    return Reply(None, [ToolCall(f"c{i}", name, json.dumps(args))])


def _scripted(steps):
    """Planner that plays `steps` in order, then (once offered only it) submits 'door'."""

    def planner(messages, tools):
        names = [t["function"]["name"] for t in tools or []]
        done = sum(m["role"] == "assistant" for m in messages)
        if names == ["submit_answer"] or done >= len(steps):
            return _call("submit_answer", {"answer": "door"}, 99)
        name, args = steps[done]
        return _call(name, args, done)
    return planner


@pytest.fixture
def run_dir(tmp_path):
    svt = make_demo_scene()
    inspector = ScriptedChat(lambda m, t: Reply(
        '{"observation": "hand on the door", "relevant_times_s": [9.5], "confidence": 0.8}'))
    svt_steps = [
        ("list_entities", {}),
        ("query_svt", BAD_QUERY),                                   # fails
        ("query_svt", TOUCHES),                                     # returns the touches
        ("inspect_frames", {"at": [9.5], "ask": "what is touched?"}),   # guided
        ("inspect_frames", {"at": [25.0], "ask": "anything else?"}),  # not guided
        ("query_svt", TOUCHES),                                     # repeat
    ]  # 6 steps with max_steps=6, so the answer comes from the forced final turn
    video_steps = [
        ("get_video_info", {}),
        ("inspect_interval", {"range": [0, 30], "ask": "what is touched?"}),
    ]
    out = tmp_path / "setting" / "base"
    (out / "traces").mkdir(parents=True)
    records = []
    for qid, gold in (("q1", "door"), ("q2", "ball")):
        results = {}
        for key, suffix, steps in (("svt", "svt", svt_steps), ("video_only", "video", video_steps)):
            result = run_agent(
                "What did the person touch?", svt if key == "svt" else None,
                ScriptedChat(_scripted(steps)), verifier=inspector,
                frames=SyntheticFrames(svt), max_steps=6,
                answer_choices=CHOICES, max_images_sent=15)
            (out / "traces" / f"{qid}.{suffix}.json").write_text(
                json.dumps(result.to_json(with_messages=True)))
            results[key] = compact_metrics(result, gold, 1.0)
        records.append(paired_record(
            {"question_id": qid, "video_id": "v", "question": "What did the person touch?",
             "answer": gold, "semantic": "object", "structural": "query"},
            results["svt"], results["video_only"]))
    (out / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "manifest.json").write_text(json.dumps({
        "max_steps": 6, "answer_protocol": "training_vocabulary_submit_answer_v3"}))
    return out


def test_measures_from_a_real_trace(run_dir):
    result = az.analyze(az.load_run(run_dir), tolerance=1.0)
    svt, video = result["modes"]["svt"], result["modes"]["video_only"]
    assert svt["sequences"]["q1"] == "LqQFFQ|S"
    assert video["sequences"]["q1"] == "GIS"
    assert svt["stops"] == {"forced": 2} and video["stops"] == {"answered": 2}
    assert svt["tools"]["query_svt"] == 6 and svt["failed"]["query_svt"] == 2
    assert "query_svt: invalid query: 'distance' is a signal" in next(iter(svt["errors"]))
    assert (svt["guided"], svt["inspections"], svt["blind"]) == (2, 4, 0)
    assert video["inspections"] == 2 and video["guided"] == 0 and video["blind"] == 2
    assert svt["repeats"] == 2  # one repeated query per question
    assert svt["tokens"]["planner_calls"] == 7 and svt["tokens"]["last_prompt"] > \
        svt["tokens"]["first_prompt"]
    assert result["paired"] == {"both": 1, "only_svt": 0, "only_video": 0, "neither": 1}
    assert result["by_type"]["semantic"] == {"object": [2, 1, 1]}


def test_report_and_summary_render(run_dir, capsys):
    assert az.main([str(run_dir), str(run_dir), "--questions"]) == 0
    text = capsys.readouterr().out
    assert "guided looks    2/4 (50%)" in text
    assert "LqQFFQ|S" in text and "-> door  (right)" in text
    assert text.count("setting/base") >= 3  # two reports and the summary table


def test_chat_format_examples_are_not_counted(run_dir):
    trace_path = run_dir / "traces" / "q1.svt.json"
    trace = json.loads(trace_path.read_text())
    demo = [{"role": "user", "content": "example question"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "demo", "type": "function",
                "function": {"name": "relate", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "demo", "content": "{}"}]
    trace["messages"][1:1] = demo  # after the system prompt, as render_chat places them
    assert az.sequence(az.tool_events(trace)) == "LqQFFQ|S"


def test_empty_svt_results_are_marked(run_dir):
    trace_path = run_dir / "traces" / "q1.svt.json"
    trace = json.loads(trace_path.read_text())
    for message in trace["messages"]:  # make the working query return nothing
        if message["role"] == "tool" and '"count": 3' in message["content"]:
            message["content"] = json.dumps({"id": "r1", "more": False, "at": [], "count": 0})
            break
    trace_path.write_text(json.dumps(trace))
    result = az.analyze(az.load_run(run_dir), tolerance=1.0)
    assert result["modes"]["svt"]["sequences"]["q1"] == "LqoFFQ|S"
    assert result["modes"]["svt"]["empty"]["query_svt"] == 1


def test_sign_test():
    assert az.sign_test(0, 0) == 1.0
    assert az.sign_test(4, 2) == pytest.approx(0.6875)
    assert az.sign_test(10, 0) < 0.01


def test_runs_with_the_standard_library_only():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(az.__file__).read_text())
    imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= {"__future__", "argparse", "json", "math", "collections", "pathlib"}


@pytest.mark.parametrize("second", ["{", '{"question_id":"q"}'])
def test_invalid_run_reports_line(tmp_path, second):
    (tmp_path / "per_question.jsonl").write_text('{"question_id":"q"}\n' + second)
    with pytest.raises(ValueError, match="jsonl:2:"):
        az.load_run(tmp_path)
