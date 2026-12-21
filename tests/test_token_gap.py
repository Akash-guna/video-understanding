import csv
import json
import sys
from types import SimpleNamespace as NS

import pytest

from svt_agent import token_gap as gap
from svt_agent.llm import CostLog, OpenAIChat


def trace(prompts, action, reasoning=None):
    calls = [dict(role="planner", prompt_tokens=n, completion_tokens=10,
                  reasoning_tokens=reasoning) for n in prompts]
    calls.insert(1, dict(role="inspector", prompt_tokens=prompts[0], completion_tokens=5))
    messages = [{"role": "assistant", "tool_calls": [{"function": {"name": name}}]}
                for name in ["example", action, "second", "final", "extra"][:len(prompts)+1]]
    return {"cost": {"calls": calls}, "messages": messages}


def sample():
    svt = trace([100, 140, 130, 155], "relate", 2)
    video = trace([60, 70, 80], "inspect_frames", 0)
    record = dict(question_id="q", svt={"total_tokens": 670}, video_only={"total_tokens": 305})
    return {"records": [record], "traces": {("q", "svt"): svt, ("q", "video_only"): video}}


def test_paired_reconciles_even_with_prompt_shrinkage():
    run = sample()
    rows, skipped = gap.paired(run)
    assert not skipped
    r = rows[0]
    assert r["gap"] == 365
    assert r["prompt_gap"] == 355 and r["completion_gap"] == 10
    assert r["initial"] == 40 and r["repeated"] == 80
    assert r["growth"] == 40
    assert r["after_relate"] == 80 and r["after_inspect_frames"] == -20
    assert r["after_second"] == -20 and "after_example" not in r
    assert r["extra_input"] == 155 and r["extra_output"] == 10
    assert r["planner_reasoning_gap"] == 8
    for data in (run["traces"], run["records"][0]):
        a, b = (("q", "svt"), ("q", "video_only")) if data is run["traces"] else ("svt", "video_only")
        data[a], data[b] = data[b], data[a]
    reverse = gap.paired(run)[0][0]
    assert all(reverse[k] == -r[k] for k in (*gap.PARTS, "gap", "planner_reasoning_gap"))


def test_exclusions():
    run = sample()
    run["records"][0]["svt"]["total_tokens"] += 1
    assert gap.paired(run)[1]["trace disagrees with recorded usage"] == 1
    del run["traces"]["q", "svt"]
    assert gap.paired(run)[1]["missing trace"] == 1
    run["records"].append(run["records"][0])
    with pytest.raises(ValueError, match="duplicate"):
        gap.paired(run)


def test_cli_legacy_traces(tmp_path, monkeypatch, capsys):
    run = sample()
    (tmp_path / "traces").mkdir()
    (tmp_path / "per_question.jsonl").write_text(json.dumps(run["records"][0]))
    for key, suffix, _ in gap.MODES:
        data = run["traces"]["q", key]
        del data["messages"]
        del data["cost"]["calls"][0]["reasoning_tokens"]
        (tmp_path / "traces" / f"q.{suffix}.json").write_text(json.dumps(data))
    output = tmp_path / "rows.csv"
    monkeypatch.setattr(sys, "argv", ["token_gap", str(tmp_path), "--csv", str(output)])
    gap.main()
    assert "unavailable" in capsys.readouterr().out
    with output.open() as f:
        row = next(csv.DictReader(f))
    assert row["planner_reasoning_gap"] == ""
    assert row["after_unknown"] == row["growth"] == "40"


@pytest.mark.parametrize("count", [None, 0, 3])
def test_optional_reasoning_count(count):
    usage = NS(prompt_tokens=20, completion_tokens=8)
    if count is not None:
        usage.completion_tokens_details = NS(reasoning_tokens=count)
    response = NS(usage=usage, choices=[NS(message=NS(content="done", tool_calls=[]),
                                           finish_reason="stop")])
    client = OpenAIChat("http://localhost:8000/v1", "test")
    client.client = NS(chat=NS(completions=NS(create=lambda **kw: response)))
    cost = CostLog()
    cost.add("planner", "test", client.chat([]))
    assert cost.to_json()["calls"][0]["reasoning_tokens"] == count
    assert cost.summary()["planner"]["completion_tokens"] == 8
