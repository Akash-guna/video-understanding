"""Ask one question about one video, with optional SVT retrieval.

  # video only (the served model must accept images)
  python -m svt_agent.run --video data/example.mp4 --question "What happens?" \
      --base-url http://localhost:8000/v1 --model svt-llm

  # hybrid SVT + video (planner and verifier can be the same server/model)
  python -m svt_agent.run --svt data/demo.svt.jsonl \
      --question "How many times does the person touch the door?" \
      --base-url http://localhost:8000/v1 --model qwen38-27b --svt-mode tracked

  # dry run with a scripted fake model (no GPU)
  python -m svt_agent.run --svt data/demo.svt.jsonl --svt-mode tracked \
      --question "..." --model fake
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import run_agent
from . import compression
from .example_selector import add_selector_flags, make_selector
from .examples import FORMATS, load_examples
from .frames import VideoFrames, frame_source_for
from .llm import OpenAIChat, Reply, ScriptedChat, ToolCall
from .svt import SVT


def fake_models():
    """A scripted planner that asks the touch-count question, and a verifier that says yes."""
    q = {"query": "count", "condition": {"op": "lt", "value": 5, "signal": {
        "op": "distance", "a": "person_1.right_wrist", "b": "door_1"}}}

    def planner(msgs, tools):
        # Count only this question's tool results, not those in chat-format examples.
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        n_tool = sum(m["role"] == "tool" for m in msgs[last_user:])
        if n_tool == 0:
            return Reply(None, [ToolCall("c1", "list_entities", "{}")])
        if n_tool == 1:
            return Reply(None, [ToolCall("c2", "query_svt", json.dumps(q))])
        if n_tool == 2:
            return Reply(None, [ToolCall("c3", "verify", json.dumps(
                {"result": "r1", "ask": "Is the person's hand touching the door?"}))])
        v = json.loads(msgs[-1]["content"])["verdicts"]
        kept = [x["at"] for x in v if x["answer"] == "yes"]
        return Reply(f"{len(kept)} times, at " + ", ".join(f"{a}-{b} s" for a, b in kept) + ".")

    verifier = ScriptedChat(lambda m, t: Reply('{"verdict": "yes", "reason": "hand on the door"}'),
                            model="fake-verifier")
    return ScriptedChat(planner, model="fake-planner"), verifier


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--svt", default=None, help="optional SVT JSONL path")
    ap.add_argument(
        "--svt-mode", choices=["class", "tracked"], default="class",
        help=("interpret SVT rows as frame-local class detections (default), or use "
              "persistent track_id values"),
    )
    ap.add_argument("--video", default=None, help="optional source video path")
    ap.add_argument("--question", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True, help="served model name, or 'fake'")
    ap.add_argument("--verifier-base-url", default=None, help="defaults to --base-url")
    ap.add_argument("--verifier-model", default=None, help="defaults to --model")
    ap.add_argument("--thinking", default="off", choices=["off", "low", "medium", "xhigh"])
    ap.add_argument("--prompt", default="fewshot", choices=["zero", "fewshot"])
    ap.add_argument(
        "--system-prompt", default=None, metavar="PATH",
        help="read the planner system prompt verbatim from a text file",
    )
    ap.add_argument("--no-verify", action="store_true",
                    help="disable all visual tools; requires --svt")
    ap.add_argument("--frames-per-clip", type=int, default=4)
    ap.add_argument("--crop-side", type=int, default=448)
    ap.add_argument("--no-crops", action="store_true",
                    help="remove crop controls and send only full frames to vision")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument(
        "--max-images-sent", type=int, default=15,
        help="hard image budget; SVT tools remain available after it is exhausted",
    )
    ap.add_argument(
        "--examples", default=None, metavar="PATH",
        help="in-context example file (e.g. svt_agent/examples.json); omitted means none",
    )
    ap.add_argument("--examples-format", choices=FORMATS, default="system",
                    help="render examples into the system prompt or as earlier chat turns")
    add_selector_flags(ap)
    ap.add_argument("--max-examples", type=int, default=None,
                    help="show at most this many usable examples (default: all, or 2 with a selector)")
    ap.add_argument("--trace", default=None, help="write the full trace JSON here")
    a = ap.parse_args(argv)
    compression.validate_format(ap, a)

    if (a.dynamic_examples or a.example_selector) and not a.examples:
        ap.error("example selection requires --examples")
    if a.max_examples is not None and a.max_examples < 0:
        ap.error("--max-examples must be nonnegative")
    if a.max_images_sent < 0:
        ap.error("--max-images-sent must be nonnegative")

    if not a.svt and not a.video:
        ap.error("provide at least one of --video or --svt")
    if not a.svt and a.no_verify:
        ap.error("video-only mode needs visual tools; remove --no-verify")

    svt = SVT.load(a.svt, mode=a.svt_mode) if a.svt else None
    system_prompt = None
    if a.system_prompt:
        prompt_path = Path(a.system_prompt)
        try:
            system_prompt = prompt_path.read_text().strip()
        except OSError as e:
            ap.error(f"cannot read --system-prompt '{prompt_path}': {e}")
        if not system_prompt:
            ap.error(f"--system-prompt '{prompt_path}' is empty")
    try:
        examples = load_examples(a.examples) if a.examples else None
    except (OSError, ValueError) as e:
        ap.error(f"cannot load --examples: {e}")
    video_path = a.video or (svt.video if svt is not None else None)
    frames = VideoFrames(video_path) if video_path else frame_source_for(svt) if svt else None
    if a.model == "fake":
        if a.example_selector or a.examples_format == "compressed":
            ap.error("model-based example preparation requires a served model")
        if svt is None:
            ap.error("the built-in fake model exercises SVT tools and requires --svt")
        planner, verifier = fake_models()
    else:
        think = a.thinking != "off"
        planner = OpenAIChat(a.base_url, a.model, thinking=think,
                             reasoning_effort=a.thinking if think else None)
        verifier = OpenAIChat(a.verifier_base_url or a.base_url, a.verifier_model or a.model,
                              thinking=False, max_tokens=256)
    if a.examples_format == "compressed":
        examples, setup_cost = compression.prepare(examples, a.base_url, a.model, not a.no_crops)
        print("COMPRESSION:", json.dumps(setup_cost))
    res = run_agent(a.question, svt, planner, verifier=verifier, frames=frames,
                    prompt_variant=a.prompt, verify=not a.no_verify, max_steps=a.max_steps,
                    frames_per_clip=a.frames_per_clip, crop_side=a.crop_side,
                    system_prompt=system_prompt, allow_crops=not a.no_crops,
                    max_images_sent=a.max_images_sent, examples=examples,
                    examples_format=a.examples_format, max_examples=a.max_examples,
                    dynamic_examples=a.dynamic_examples,
                    example_selector=make_selector(a.example_selector, a.base_url, a.model))
    if a.example_selector:
        print("Selected via", res.selection_route, res.example_questions)
    print("ANSWER:", res.answer)
    print("STOP:", res.stop_reason, "| steps:", res.steps)
    for q in res.queries:
        print("QUERY:", json.dumps(q.get("parsed") or q["args"]), "| ok" if q["ok"] else f"| {q.get('error')}")
    for v in res.verifications:
        print("VERIFY:", json.dumps(v["verdicts"]))
    for inspection in res.video_inspections:
        print("INSPECT:", json.dumps(inspection))
    print("COST:", json.dumps(res.cost["summary"]))
    if a.trace:
        trace = Path(a.trace)
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text(json.dumps(res.to_json(with_messages=True), indent=1))


if __name__ == "__main__":
    main()
