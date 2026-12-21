import json

import pytest
from PIL import Image

from svt_agent.agent import run_agent
from svt_agent.examples import DEFAULT_EXAMPLES, load_examples, select_dynamic, usable
from svt_agent.frames import VideoInfo
from svt_agent.llm import CostLog, Reply, ScriptedChat
from svt_agent.svt import SVT
from svt_agent.tools import ToolBox

CLASSES = ["cup/glass/bottle", "book", "table", "towel", "sofa/couch", "refrigerator", "laptop"]


class FakeVideo:
    def info(self):
        return VideoInfo(fps=1, width=200, height=100, n_frames=32)

    def get(self, frame):
        return Image.new("RGB", (200, 100), (frame * 7 % 255, 20, 30))


@pytest.fixture
def class_svt(tmp_path):
    """A trackerless SVT containing every class the bundled examples refer to."""
    rows = [{"_meta": {"fps": 1, "width": 200, "height": 100, "n_frames": 32,
                       "tracked": False, "video": None}}]
    for frame in range(32):
        rows.append({"frame": frame, "detection_id": 0, "cls": "person",
                     "box": [10, 10, 60, 90],
                     "kp": {"right_wrist": [55, 50, 0.9], "left_wrist": [15, 50, 0.9]}})
        for index, cls in enumerate(CLASSES, 1):
            x = 40 + 18 * index
            rows.append({"frame": frame, "detection_id": index, "cls": cls,
                         "box": [x, 40, x + 15, 60]})
    path = tmp_path / "scene.svt.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return SVT.load(path)


def _vision():
    return ScriptedChat(lambda m, t: Reply(json.dumps(
        {"observation": "ok", "relevant_times_s": [1.0], "confidence": 0.9})), model="v")


def _answer_immediately(seen):
    def planner(messages, tools):
        seen.append(list(messages))
        return Reply("done")
    return ScriptedChat(planner)


def test_bundled_examples_load_and_cover_both_modes():
    examples = load_examples()
    assert len(examples) >= 5
    video_only = {"get_video_info", "inspect_frames", "inspect_interval"}
    assert usable(examples, video_only), "video-only runs need at least one example"
    assert any("relate" in example.tools for example in examples)


def test_bundled_example_svt_calls_execute(class_svt):
    """Every query_svt and relate call in the examples runs against a real class SVT."""
    box = ToolBox(class_svt, CostLog(), enable_verify=False)
    for example in load_examples():
        for step in example.steps:
            if step.tool in {"query_svt", "relate", "list_entities"}:
                out = box.call(step.tool, json.dumps(step.args))
                assert "error" not in out, (example.question, step.tool, out)


def test_invalid_example_is_rejected_with_its_position(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"question": "q", "answer": "a", "steps": [
        {"tool": "query_svt", "args": {"query": "when", "condition": {"op": "nearby"}},
         "result": {}}]}]))
    with pytest.raises(ValueError, match="example 1: step 1"):
        load_examples(path)


def test_unknown_tool_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"question": "q", "answer": "a", "steps": [
        {"tool": "teleport", "args": {}, "result": {}}]}]))
    with pytest.raises(ValueError, match="unknown tool"):
        load_examples(path)


def test_no_examples_leaves_conversation_unchanged(class_svt):
    seen = []
    result = run_agent("q", class_svt, _answer_immediately(seen), verify=False)
    assert len(seen[0]) == 2 and result.examples_used == 0
    assert "Worked examples" not in seen[0][0]["content"]


def test_system_format_appends_transcripts(class_svt):
    seen = []
    result = run_agent("Which object?", class_svt, _answer_immediately(seen),
                       verifier=_vision(), frames=FakeVideo(),
                       examples=load_examples(), examples_format="system")
    system = seen[0][0]["content"]
    assert "Worked examples" in system and "relate: {" in system
    assert [m["role"] for m in seen[0]] == ["system", "user"]
    assert seen[0][1]["content"] == "Which object?"
    assert result.examples_used == len(load_examples())


def test_chat_format_prepends_paired_tool_turns(class_svt):
    seen = []
    run_agent("Which object?", class_svt, _answer_immediately(seen),
              verifier=_vision(), frames=FakeVideo(), examples=load_examples(),
              examples_format="chat", max_examples=2)
    msgs = seen[0]
    assert msgs[1]["content"].startswith("Example question:")
    assert msgs[-1] == {"role": "user", "content": "Which object?"}
    assert sum(m["content"].startswith("Example question:")
               for m in msgs if m["role"] == "user") == 2
    for index, message in enumerate(msgs):
        for call in message.get("tool_calls", []):
            assert msgs[index + 1]["tool_call_id"] == call["id"]


def test_submit_mode_examples_end_with_submit_answer(class_svt):
    seen = []
    run_agent("Which object?", class_svt, _answer_immediately(seen),
              verifier=_vision(), frames=FakeVideo(), examples=load_examples(),
              examples_format="chat", max_examples=1, answer_choices=["bag", "book"],
              max_steps=1)
    calls = [c["function"]["name"] for m in seen[0] for c in m.get("tool_calls", [])]
    assert calls[-1] == "submit_answer"


def test_video_only_run_drops_svt_examples():
    seen = []
    result = run_agent("What happens?", None, _answer_immediately(seen),
                       verifier=_vision(), frames=FakeVideo(), examples=load_examples())
    system = seen[0][0]["content"]
    assert result.examples_used >= 1
    assert "relate:" not in system and "query_svt:" not in system


def test_no_crops_run_strips_crop_arguments(class_svt):
    seen = []
    run_agent("q", class_svt, _answer_immediately(seen), verifier=_vision(),
              frames=FakeVideo(), examples=load_examples(), allow_crops=False)
    assert '"crop"' not in seen[0][0]["content"]


def test_examples_file_is_the_default_path():
    assert DEFAULT_EXAMPLES.name == "examples.json" and DEFAULT_EXAMPLES.exists()


@pytest.mark.parametrize("hybrid", [False, True])
def test_meta_keeps_same_demos_and_adds_strategy(class_svt, hybrid):
    prompts = {}
    for fmt in ("system", "meta"):
        seen = []
        run_agent("Which object?", class_svt if hybrid else None, _answer_immediately(seen),
                  verifier=_vision(), frames=FakeVideo(), examples=load_examples(),
                  examples_format=fmt, allow_crops=False)
        prompts[fmt] = seen[0][0]["content"]
    assert "Strategy —" not in prompts["system"]
    assert "Strategy —" in prompts["meta"]
    assert "most uncertain boundary" in prompts["meta"]
    for example in load_examples():
        assert (example.question in prompts["meta"]) == (example.question in prompts["system"])
    assert ("query_svt" in prompts["meta"]) == hybrid


@pytest.mark.parametrize("question,indices", [
    ("Which object did they pick up?", [0]),
    ("What is the person holding?", [0]),
    ("What COLOUR was the bag?", [1]),
    ("How many times did they sit?", [2]),
    ("Did they sit before opening the door?", [3]),
    ("Was the person holding a book at the end?", [4]),
    ("What happened?", [5]),
    ("Unrecognised request", [5]),
    ("What did they touch after sitting?", [3, 0]),
    ("How often did they pick up a bag before sitting?", [2, 3]),
])
def test_dynamic_question_selection(question, indices):
    examples = load_examples()
    assert select_dynamic(question, examples) == [examples[i] for i in indices]


def test_dynamic_limits_and_empty_candidates():
    examples = load_examples()
    question = "How often did they pick up a bag before sitting?"
    assert select_dynamic(question, [], 1) == []
    assert select_dynamic(question, examples, 0) == []
    assert select_dynamic(question, examples, 1) == [examples[2]]
    assert select_dynamic(question, examples, 3) == [examples[i] for i in (2, 3, 0)]


@pytest.mark.parametrize("fmt", ["system", "chat", "meta"])
@pytest.mark.parametrize("hybrid", [True, False])
def test_dynamic_agent_filters_before_ranking(class_svt, fmt, hybrid):
    seen = []
    examples = load_examples()
    result = run_agent("What color is the bag?", class_svt if hybrid else None,
                       _answer_immediately(seen), verifier=_vision(), frames=FakeVideo(),
                       examples=examples, examples_format=fmt, dynamic_examples=True,
                       allow_crops=False, max_examples=1)
    selected = examples[1 if hybrid else 5]
    assert result.examples_used == 1
    assert result.to_json()["example_questions"] == [selected.question]
    prompt = json.dumps(seen[0])
    assert selected.question in prompt and examples[0].question not in prompt
    assert '"crop"' not in str(seen[0]) and "'crop'" not in str(seen[0])


def test_dynamic_manifest_prevents_mixing_selection_policies(tmp_path, monkeypatch):
    from svt_agent import eval_agqa

    args = ["--model", "test", "--examples", str(DEFAULT_EXAMPLES), "--out-dir", str(tmp_path)]
    monkeypatch.setattr(eval_agqa, "eligible_video_ids", lambda *args: set())
    monkeypatch.setattr(eval_agqa, "video_ids_with_questions", lambda *args: [])
    monkeypatch.setattr(eval_agqa, "sample_questions", lambda *args: [])
    with pytest.raises(ValueError, match="no AGQA questions"):
        eval_agqa.main(args + ["--dynamic-examples"])
    assert json.loads((tmp_path / "manifest.json").read_text())["example_selection"] == "dynamic_v1"
    with pytest.raises(ValueError, match="different benchmark configuration"):
        eval_agqa.main(args)


@pytest.mark.parametrize("question,route,index", [
    ("How many times did they sit?", "rules", 2),
    ("What is the colour of the towel?", "rules", 1),
    ("What did they do following the opening of the fridge?", "llm", 3),
    ("What happened?", "llm", 3),
    ("What did they touch after sitting?", "llm", 3),
])
def test_hybrid_routing(question, route, index):
    from svt_agent.example_selector import ExampleSelector

    examples = load_examples()
    def choose(messages, tools):
        assert route == "llm" and not tools
        request = json.loads(messages[1]["content"])
        assert request["question"] == question
        assert all(set(o) == {"id", "question", "tools"} for o in request["options"])
        return Reply("[4]")

    cost = CostLog()
    chosen, via = ExampleSelector("hybrid", ScriptedChat(choose)).select(
        question, examples, None, cost)
    assert via == route and chosen == [examples[index]]
    assert len(cost.calls) == (route == "llm")


@pytest.mark.parametrize("bad", ["", "[]", "[0]", "[1,1]", "[true]", "[7]", "[1,2,3]",
                                 "{}", "1", "[[1]]", "[1.0]", "Here is my answer."])
def test_invalid_selector_replies_cost_tokens_and_revert_to_rules(bad):
    from svt_agent.example_selector import ExampleSelector

    cost = CostLog()
    examples = load_examples()
    model = ScriptedChat([Reply(bad)])
    chosen, route = ExampleSelector("llm", model).select("What colour?", examples, None, cost)
    assert route == "fallback_invalid" and chosen == [examples[1]]
    assert cost.summary()["selector"]["calls"] == 1


def test_selector_timeout_and_no_choice_paths():
    from svt_agent.example_selector import ExampleSelector

    def timeout(messages, tools):
        raise TimeoutError()

    examples = load_examples()
    selector = ExampleSelector("llm", ScriptedChat(timeout))
    cost = CostLog()
    assert selector.select("q", examples, 0, cost) == ([], "empty")
    assert selector.select("q", [], None, cost) == ([], "empty")
    assert selector.select("q", examples[-1:], None, cost) == (examples[-1:], "single")
    assert selector.select("What color?", examples, 1, cost) == ([examples[1]], "fallback_TimeoutError")
    assert not cost.calls


def test_selector_cost_included_once_outside_planner(class_svt):
    from svt_agent.analyze_agqa import token_profile
    from svt_agent.eval_agqa import compact_metrics
    from svt_agent.example_selector import ExampleSelector
    from svt_agent.token_gap import split_calls, components, PARTS

    seen = []
    examples = load_examples()
    selector = ExampleSelector("llm", ScriptedChat([
        Reply("[4,1]", prompt_tokens=221, completion_tokens=5, latency_s=0.35)]))
    result = run_agent("Which object did they pick up?", class_svt, _answer_immediately(seen),
                       frames=FakeVideo(), verifier=_vision(), examples=examples,
                       example_selector=selector, max_steps=1)
    assert result.selection_route == "llm" and result.steps == 1
    assert result.example_questions == [examples[i].question for i in (3, 0)]
    assert len(seen[0]) == 2
    metrics = compact_metrics(result, "done", 1.0)
    profile = token_profile(result.to_json())
    assert metrics["llm_calls"] == 2 and metrics["llm_latency_s"] == 0.35
    assert profile["selector_tokens"] == 226 and profile["visual_tokens"] == 0
    assert metrics["total_tokens"] == profile["planner_tokens"] + 226
    parts = components(*split_calls(result.to_json(), metrics), 1)
    assert parts["selector_input"] == 221 and parts["selector_output"] == 5
    assert sum(parts[k] for k in PARTS) == metrics["total_tokens"]
    video = run_agent("Which object did they pick up?", None, _answer_immediately([]),
                      frames=FakeVideo(), verifier=_vision(), examples=examples,
                      example_selector=selector)
    assert video.selection_route == "single" and video.example_questions == [examples[-1].question]


def test_selector_cli_and_manifest(tmp_path, monkeypatch):
    from svt_agent import eval_agqa

    args = ["--model", "test", "--examples", str(DEFAULT_EXAMPLES), "--out-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        eval_agqa.parse_args(args + ["--dynamic-examples", "--example-selector", "llm"])
    monkeypatch.setattr(eval_agqa, "eligible_video_ids", lambda *args: set())
    monkeypatch.setattr(eval_agqa, "video_ids_with_questions", lambda *args: [])
    monkeypatch.setattr(eval_agqa, "sample_questions", lambda *args: [])
    with pytest.raises(ValueError, match="no AGQA questions"):
        eval_agqa.main(args + ["--example-selector", "hybrid"])
    with pytest.raises(ValueError, match="different benchmark configuration"):
        eval_agqa.main(args + ["--example-selector", "llm"])


def test_question_conditioned_compression(class_svt):
    from svt_agent.analyze_agqa import token_profile
    from svt_agent.eval_agqa import compact_metrics
    from svt_agent.token_gap import components, split_calls, PARTS

    originals = load_examples()
    inputs = []

    def summarize(messages, tools):
        assert not tools
        data = json.loads(messages[1]["content"])
        assert set(data) == {"target_question", "worked_examples"}
        inputs.append(data)
        n = data["worked_examples"].count("\nExample ")
        text = "Emphasize counting." if "many" in data["target_question"] else "Emphasize order."
        result = {str(i): f"{text} Evidence {i}." for i in range(n, 0, -1)}
        return Reply(json.dumps(result), prompt_tokens=300, completion_tokens=10, latency_s=0.5)

    compressor = ScriptedChat(summarize)
    for question, hybrid in [("How many events?", True), ("Which was first?", True),
                             ("Which was first?", False)]:
        seen = []
        result = run_agent(question, class_svt if hybrid else None,
                           _answer_immediately(seen), frames=FakeVideo(), verifier=_vision(),
                           examples=originals, examples_format="compressed", compressor=compressor,
                           allow_crops=False)
        expected = originals if hybrid else originals[-1:]
        assert inputs[-1]["target_question"] == question
        assert '"crop"' not in inputs[-1]["worked_examples"]
        assert result.example_questions == [e.question for e in expected]
        assert result.selection_route == "compressed"
        system = seen[0][0]["content"]
        assert ("Emphasize counting." in system) == ("many" in question)
        assert "image_budget" not in system
        for i, example in enumerate(expected, 1):
            assert example.question in system
            assert " -> ".join(s.tool for s in example.steps) in system
            assert f"Evidence {i}.\nAnswer: {example.answer}" in system
        if not hybrid:
            assert "query_svt" not in system and "query_svt" not in inputs[-1]["worked_examples"]
        metrics = compact_metrics(result, "done", 1.0)
        profile = token_profile(result.to_json())
        assert metrics["llm_calls"] == 2 and metrics["llm_latency_s"] == 0.5
        assert profile["compressor_tokens"] == 310 and profile["visual_tokens"] == 0
        assert metrics["total_tokens"] == profile["planner_tokens"] + 310
        parts = components(*split_calls(result.to_json(), metrics), 1)
        assert parts["compressor_input"] == 300 and parts["compressor_output"] == 10
        assert sum(parts[k] for k in PARTS) == metrics["total_tokens"]
    assert len(inputs) == 3 and all(e.summary is None for e in originals)


@pytest.mark.parametrize("bad", [
    "invalid", "{}", '{"1":"one","1":"two"}', '{"1":"a","2":"b"}',
    '{"1":"crop the hand"}', '{"1":"query_svt result"}', '{"1":null}', '{"1":""}',
])
def test_compression_falls_back_to_full_transcript(bad):
    seen = []
    result = run_agent("What happened?", None, _answer_immediately(seen), frames=FakeVideo(),
                       verifier=_vision(), examples=load_examples(), examples_format="compressed",
                       compressor=ScriptedChat([Reply(bad)]), allow_crops=False)
    assert result.selection_route == "fallback_invalid"
    assert result.examples_used == 1 and result.cost["summary"]["compressor"]["calls"] == 1
    assert "image_budget" in seen[0][0]["content"]


def test_compression_skip_and_timeout():
    from svt_agent.compression import compress

    def timeout(messages, tools):
        raise TimeoutError()

    cost = CostLog()
    examples = load_examples()
    assert compress("q", [], None, cost, True) == ([], "empty")
    assert compress("q", examples, ScriptedChat(timeout), cost, True) == (
        examples, "fallback_TimeoutError")
    assert not cost.calls


def test_compression_is_independent_of_selection():
    from svt_agent.eval_agqa import parse_args

    args = ["--model", "test", "--examples-format", "compressed"]
    with pytest.raises(SystemExit):
        parse_args(args)
    args += ["--examples", str(DEFAULT_EXAMPLES)]
    assert parse_args(args).examples_format == "compressed"
    for flags in (["--dynamic-examples"], ["--example-selector", "llm"], ["--max-examples", "2"]):
        with pytest.raises(SystemExit):
            parse_args(args + flags)


@pytest.mark.parametrize("fmt", ["compressed", "guided"])
def test_compression_evaluation_and_resume(class_svt, tmp_path, monkeypatch, fmt):
    from svt_agent import compression, eval_agqa as ev
    from svt_agent.llm import ToolCall

    question = dict(question_id="X-1", video_id="X", question="Test?", answer="yes")
    monkeypatch.setattr(ev, "eligible_video_ids", lambda *a: {"X"})
    monkeypatch.setattr(ev, "video_ids_with_questions", lambda *a: ["X"])
    monkeypatch.setattr(ev, "sample_questions", lambda *a: [question])
    monkeypatch.setattr(ev, "load_answer_vocabulary", lambda *a: {})
    monkeypatch.setattr(ev, "answer_choices_for_question", lambda *a: ["yes", "no"])
    monkeypatch.setattr(ev, "VideoFrames", lambda *a: FakeVideo())
    monkeypatch.setattr(ev.SVT, "load", lambda *a, **kw: class_svt)

    def answer(messages, tools):
        return Reply(None, [ToolCall("test", "submit_answer", '{"answer":"yes"}')])

    monkeypatch.setattr(ev, "OpenAIChat", lambda *a, **kw: ScriptedChat(answer))
    replies = [Reply(json.dumps({str(i): "Saw evidence." for i in range(1, n + 1)}),
                     prompt_tokens=120, completion_tokens=10) for n in (6, 1)]
    if fmt == "guided":
        replies = [Reply(json.dumps({"full": [3, 4], "summaries": {
            str(i): "Saw evidence." for i in [1, 2, 5, 6]}}))]
    compressor = ScriptedChat(replies)
    monkeypatch.setattr(compression, "make_compressor", lambda *a: compressor)
    args = ["--examples", str(DEFAULT_EXAMPLES), "--examples-format", fmt,
            "--model", "test", "--out-dir", str(tmp_path)]
    for _ in range(2):
        summary = ev.main(args)
        version = "guided_top_two_v2" if fmt == "guided" else "question_conditioned_v2"
        assert summary["config"]["example_compression"] == version
        assert summary["svt"]["llm_calls"] == 2
        assert summary["video_only"]["llm_calls"] == (1 if fmt == "guided" else 2)
        assert not (tmp_path / "compression.json").exists()
        row = json.loads((tmp_path / "per_question.jsonl").read_text())
        assert row["svt"]["examples_used"] == 6 and row["video_only"]["examples_used"] == 1
        assert row["svt"]["selection_route"] == fmt
        assert row["video_only"]["selection_route"] == ("single" if fmt == "guided" else fmt)
        assert 'submit_answer: {"answer":"2"}' in json.loads(
            (tmp_path / "traces/X-1.svt.json").read_text())["messages"][0]["content"]


def test_guided_preserves_two_ranked_transcripts_and_summarizes_rest(class_svt):
    from svt_agent.examples import render_system

    examples = load_examples()
    first, second = examples[3], examples[0]
    question = "What object did the person touch before sitting?"
    expected = [first, second, examples[1], examples[2], examples[4], examples[5]]
    seen = []

    def rank(messages, tools):
        data = json.loads(messages[1]["content"])
        assert set(data) == {"target_question", "worked_examples"}
        assert data["target_question"] == question
        assert data["worked_examples"] == render_system(examples)
        assert not tools
        return Reply(json.dumps({"full": [4, 1], "summaries": {
            str(i): f"Short observation {i}." for i in [6, 5, 3, 2]}}))

    result = run_agent(question, class_svt, _answer_immediately(seen), frames=FakeVideo(),
                       verifier=_vision(), examples=examples, examples_format="guided",
                       compressor=ScriptedChat(rank))
    assert result.selection_route == "guided"
    assert result.guided_templates == [first.question, second.question]
    assert result.example_questions == [e.question for e in expected]
    assert result.cost["summary"]["compressor"]["calls"] == 1
    prompt = seen[0][0]["content"]
    assert "Follow Example 1" in prompt and "Use Example 2" in prompt
    # Both unabridged transcripts appear verbatim with original tool args and results.
    assert render_system([first, second]).split("\n\n", 1)[1] in prompt
    assert prompt.count("Brief reference") == 4
    for i in [2, 3, 5, 6]:
        assert f"Short observation {i}.\nAnswer: {examples[i-1].answer}" in prompt
    assert all(e.summary is None for e in examples)


@pytest.mark.parametrize("raw,route", [
    ('{"full":[4,4]}', "fallback_ranking"),
    ('{"full":[true,2]}', "fallback_ranking"),
    ('{"full":[0,7]}', "fallback_ranking"),
    ('{"full":[4,1],"summaries":{}}', "fallback_summary"),
    ('{"full":[4,1],"summaries":{"2":null}}', "fallback_summary"),
    ('oops', "fallback_invalid"),
])
def test_guided_fallback_keeps_exactly_two_templates(raw, route, class_svt):
    examples = load_examples()
    seen = []
    result = run_agent("How often did they sit?", class_svt, _answer_immediately(seen),
                       frames=FakeVideo(), verifier=_vision(), examples=examples,
                       examples_format="guided", allow_crops=False, compressor=ScriptedChat([Reply(raw)]))
    assert result.selection_route == route
    assert len(set(result.guided_templates)) == 2
    assert result.guided_templates[0] == examples[3 if route == "fallback_summary" else 2].question
    assert seen[0][0]["content"].count("Brief reference") == 4
    assert '"crop"' not in seen[0][0]["content"]


def test_guided_video_only_skips_ranking_and_preserves_submission():
    seen = []
    result = run_agent("What happens?", None, _answer_immediately(seen), frames=FakeVideo(),
                       verifier=_vision(), examples=load_examples(), examples_format="guided",
                       compressor=ScriptedChat([]), answer_choices=["book", "bag"], max_steps=1)
    assert result.selection_route == "single"
    assert result.guided_templates == [load_examples()[-1].question]
    assert "compressor" not in result.cost["summary"]
    prompt = seen[0][0]["content"]
    assert "Example 2" not in prompt and "query_svt" not in prompt
    assert 'submit_answer: {"answer":"sweeping the floor"}' in prompt
    assert "image_budget" in prompt


def test_guided_two_candidates_can_reverse_the_order():
    from svt_agent.compression import compress

    examples = load_examples()[:2]
    replies = ScriptedChat([Reply('{"full":[2,1],"summaries":{}}')])
    chosen, route = compress("What color?", examples, replies, CostLog(), True, guided=True)
    assert route == "guided" and chosen == examples[::-1]


def test_partial_compression_keeps_usable_summaries_and_diagnostics(class_svt):
    from svt_agent.eval_agqa import compact_metrics

    seen = []
    raw = ('{"1":"Verify the object near the wrist.\\nCheck the frame.",'
           '"2":"The towel was white.", "3":null, "4":"One", "4":"Two",'
           '"6":"They sweep in every sample."}')
    result = run_agent("Which object?", class_svt, _answer_immediately(seen),
                       frames=FakeVideo(), verifier=_vision(), examples=load_examples(),
                       examples_format="compressed", compressor=ScriptedChat([Reply(raw)]))
    assert result.selection_route == "fallback_partial"
    assert result.compression_info["accepted_ids"] == [1, 2, 6]
    assert result.to_json()["compression_info"]["raw_response"] == raw
    prompt = seen[0][0]["content"]
    assert "Verify the object near the wrist. Check the frame." in prompt
    assert "Evidence: The towel was white." in prompt
    assert "Evidence: They sweep in every sample." in prompt
    assert prompt.count("image_budget") == 3
    metrics = compact_metrics(result, "done", 0.2)
    assert metrics["compression_accepted"] == 3 and metrics["compression_requested"] == 6
    assert metrics["compression_rejections"] == {
        "3": "not_string", "4": "duplicate_id", "5": "missing"}
    assert "raw_response" not in json.dumps(metrics)


@pytest.mark.parametrize("guided", [False, True])
def test_schema_reaches_model_and_preserves_original_tool_ids(guided):
    from types import SimpleNamespace as NS
    from svt_agent.compression import compress, make_compressor

    client = make_compressor("guided" if guided else "compressed", "http://localhost:8000/v1", "test")
    examples = load_examples()
    ids = [str(i) for i in range(1, len(examples)+1)]
    summaries = {i: "Verify the visual evidence." for i in ids}
    if guided:
        summaries["2"] = summaries["6"] = ""
        summaries["3"] = "Two of three candidates were visually confirmed."
    raw = json.dumps({"full": [6, 2], "summaries": summaries} if guided else summaries)

    def create(**kwargs):
        fmt = kwargs["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        schema = fmt["json_schema"]["schema"]
        if guided:
            assert schema["properties"]["full"]["items"]["enum"] == [1, 2, 3, 4, 5, 6]
            schema = schema["properties"]["summaries"]
        assert schema["required"] == ids and not schema["additionalProperties"]
        message = NS(content=raw, tool_calls=[])
        return NS(choices=[NS(message=message, finish_reason="stop")],
                  usage=NS(prompt_tokens=120, completion_tokens=60))

    client.client = NS(chat=NS(completions=NS(create=create)))
    info = {}
    chosen, route = compress("q", examples, client, CostLog(), True, guided=guided, diagnostics=info)
    assert route == ("guided" if guided else "compressed")
    assert len(info["accepted_ids"]) == info["requested"] == (4 if guided else 6)
    if guided:
        assert info["full_ids"] == [6, 2]
        assert chosen[:2] == [examples[5], examples[1]]


@pytest.mark.parametrize("tool,args", [
    ("inspect_frames", {"at": [2.0]}),
    ("inspect_interval", {"range": [1, 2], "n": 1}),
])
@pytest.mark.parametrize("unknown", ["closet", ".*", "missing laptop"])
def test_unknown_crop_class_is_recoverable(class_svt, tool, args, unknown):
    cost = CostLog()
    box = ToolBox(class_svt, cost, frames=FakeVideo(), verifier=_vision(), max_images_sent=1)
    args["ask"] = "what happened?"
    args["crop"] = {"entities": [unknown]}
    bad = box.call(tool, json.dumps(args))
    assert "unknown class" in bad["error"] and "omit crop" in bad["error"]
    assert len(cost.tool_errors) == 1 and box.visual_images_sent == 0
    del args["crop"]
    assert "error" not in box.call(tool, json.dumps(args))
    assert box.visual_images_sent == 1
