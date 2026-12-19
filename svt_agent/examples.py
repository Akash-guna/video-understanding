"""In-context examples for the planner: worked tool-use trajectories.

An example is a question, the tool calls that answer it with their results, and the final
answer. Examples are stored as JSON (see ``examples.json``) and rendered in one of five ways:

  guided : two full templates followed by concise references
  compressed : original questions, tool sequences and answers with question-specific evidence summaries
  system : text transcripts appended to the system prompt
  meta   : system transcripts with strategy selection and recovery examples
  chat   : earlier conversation turns with real tool calls and tool results

Examples are hand-written on made-up videos. Never build them from evaluation videos.
An example is shown only when every tool it calls is available in the current run, so
video-only runs automatically drop examples that use SVT tools.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import dsl

DEFAULT_EXAMPLES = Path(__file__).with_name("examples.json")
FORMATS = ("system", "chat", "meta", "compressed", "guided")
META_GUIDE = """Choose a strategy by the evidence the question requires. Examples of adapting a plan:
- "What did they carry after standing up?" Locate standing first, then inspect the
following frames for the carried object. If already standing, look earlier for the transition.
- "Which activity lasted longer?" Estimate both start and end times. If the duration
ranges overlap, spend the next frames on the most uncertain boundary.
- "Did they lift a lamp but leave the vase untouched?" Check both conditions separately.
A gap in the view of the vase leaves the second condition unresolved.
Stop once the required facts are supported. If evidence is missing, target that gap
instead of repeating the same call."""
KNOWN_TOOLS = {"list_entities", "query_svt", "relate", "verify",
               "get_video_info", "inspect_frames", "inspect_interval"}

SYSTEM_HEADER = (
    "Worked examples follow. They come from other videos, so their classes, times and "
    "results do not describe your video. Copy the strategy, not the answers."
)
CHAT_NOTE = (
    "The conversation starts with worked examples on other videos; each begins with "
    "\"Example question\". Their classes, times and results do not describe your video. "
    "Copy the strategy, not the answers."
)


@dataclass
class Step:
    tool: str
    args: dict
    result: dict
    note: str | None = None  # short reasoning shown before the call


@dataclass
class Example:
    question: str
    steps: list[Step]
    answer: str
    note: str | None = None  # strategy shown in meta format
    summary: str | None = None
    tools: set[str] = field(init=False)

    def __post_init__(self):
        self.tools = {step.tool for step in self.steps}


def load_examples(path: str | Path = DEFAULT_EXAMPLES) -> list[Example]:
    """Load and validate examples. Raises ValueError naming the bad example."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("examples") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty list of examples")
    examples = []
    for index, item in enumerate(items, 1):
        try:
            examples.append(_parse_example(item))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: example {index}: {error}") from error
    return examples


def _parse_example(item: dict) -> Example:
    if not isinstance(item, dict):
        raise TypeError("an example must be an object")
    question, answer = item["question"], item["answer"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string")
    steps = []
    for number, raw in enumerate(item["steps"], 1):
        tool, args, result = raw["tool"], raw.get("args", {}), raw["result"]
        if tool not in KNOWN_TOOLS:
            raise ValueError(f"step {number}: unknown tool '{tool}'")
        if not isinstance(args, dict) or not isinstance(result, dict):
            raise TypeError(f"step {number}: args and result must be objects")
        _check_args(tool, args, number)
        steps.append(Step(tool, args, result, raw.get("note")))
    if not steps:
        raise ValueError("an example needs at least one step")
    return Example(question.strip(), steps, answer.strip(), item.get("note"))


def _check_args(tool: str, args: dict, number: int) -> None:
    """Reject calls the real tools would refuse, so examples never teach bad syntax."""

    where = f"step {number} ({tool})"
    if tool == "query_svt":
        try:
            dsl.parse_compact_query(args)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{where}: invalid query: {error}") from error
    elif tool == "relate":
        source = args.get("source")
        if not isinstance(source, dict) or not source.get("entity") or "target" not in args:
            raise ValueError(f"{where}: needs source.entity and target")
    elif tool == "verify":
        if not isinstance(args.get("result"), str) or not isinstance(args.get("ask"), str):
            raise ValueError(f"{where}: needs result and ask strings")
    elif tool == "inspect_frames":
        at = args.get("at")
        if not isinstance(at, list) or not 1 <= len(at) <= 8 or "ask" not in args:
            raise ValueError(f"{where}: needs 1-8 times in at, and ask")
    elif tool == "inspect_interval":
        span = args.get("range")
        if not isinstance(span, list) or len(span) != 2 or "ask" not in args:
            raise ValueError(f"{where}: needs range [start, end] and ask")


def usable(examples: list[Example], tool_names: set[str],
           limit: int | None = None) -> list[Example]:
    """Examples whose every tool is available, in file order, at most ``limit``."""

    chosen = [example for example in examples if example.tools <= tool_names]
    return chosen if limit is None else chosen[:limit]


# In priority order for questions needing more than one strategy. Apply the
# same rules to demonstration questions, so custom files need no annotations.
_INTENTS = {
    "count": r"how many|how often|number of times|twice|more than once",
    "appearance": r"colou?rs?|shade|appearance|look like|wear(?:ing|s)?|wore|pattern|texture",
    "order": r"before|after|earlier|later|first|last|while|during|until|longer|shorter|then",
    "boundary": r"beginning|start|end|initially|finally",
    "interaction": (r"(?:what|which) (?:object|item|thing)s?|interact\w*|touch\w*|"
                    r"pick\w*|put\w*|grab\w*|hold\w*|held|carry\w*|carried|take|took|taking"),
    "activity": r"doing|happen\w*|activit\w*|actions?",
}
_STOP = set("a an the and or to of in on at from for is was were are did does do "
            "what which how person they he she video".split())


def _features(question: str) -> tuple[list[str], set[str]]:
    text = " ".join(re.findall(r"\w+", question.casefold()))
    intents = [name for name, pattern in _INTENTS.items()
               if re.search(rf"\b(?:{pattern})\b", text)]
    return intents, set(text.split()) - _STOP


def select_dynamic(question: str, candidates: list[Example],
                   limit: int | None = None) -> list[Example]:
    """Select one demo per relevant strategy from tool-compatible candidates."""
    if limit is None:
        limit = 2
    if limit <= 0 or not candidates:
        return []
    intents, words = _features(question)
    features = [_features(e.question) for e in candidates]
    # Prefer examples matching the wording, preserving file order on ties.
    ranked = sorted(range(len(candidates)),
                    key=lambda i: len(words & features[i][1]), reverse=True)
    chosen = []
    covered = set()
    for intent in intents:
        if intent in covered:
            continue
        matches = [i for i in ranked if intent in features[i][0]]
        if matches:
            # A plain interaction should prefer the general retrieval demo
            # over a demo that also requires a time boundary.
            best = min(matches, key=lambda i: len(set(features[i][0]) - set(intents)))
            chosen.append(candidates[best])
            covered.update(features[best][0])
            if len(chosen) == limit:
                break
    if chosen:
        return chosen
    # Without an intent match, use vocabulary overlap or the general video demo.
    best = ranked[0]
    if not words & features[best][1]:
        best = next((i for i in ranked if "activity" in features[i][0]), best)
    return [candidates[best]]


def without_crops(examples: list[Example]) -> list[Example]:
    """Copies with crop arguments removed, for runs where cropping is disabled."""

    out = []
    for example in examples:
        steps = [Step(step.tool, {k: v for k, v in step.args.items() if k != "crop"},
                      step.result, step.note) for step in example.steps]
        out.append(Example(example.question, steps, example.answer, example.note, example.summary))
    return out


def render_system(examples: list[Example], submit: bool = False, *, meta: bool = False,
                  compressed: bool = False, guided: bool = False) -> str:
    """Text transcripts to append to the system prompt."""

    if not examples:
        return ""
    blocks = [SYSTEM_HEADER]
    if guided:
        guide = (
            "Follow Example 1 as your primary template. Use its tool order, argument structure, "
            "verification steps and answer format when applicable. "
        )
        if len(examples) > 1:
            guide += ("Use Example 2 for complementary steps or when the first plan does not fit. "
                      "Follow one coherent plan and avoid repeating work. ")
        blocks.append(guide + "Adapt objects, times and thresholds to this video. Use only the "
                      "current tool results as evidence. Skip unnecessary steps and answer once supported.")
    if meta:
        blocks.append(META_GUIDE)
    for number, example in enumerate(examples, 1):
        title = f"Example {number}"
        if guided and number > 2:
            title = f"Brief reference {number}"
        lines = [title, f"Q: {example.question}"]
        if meta and example.note:
            lines.append(f"Strategy — {example.note}")
        if compressed or (guided and number > 2):
            if compressed and not example.summary:
                raise ValueError("prepare compressed demonstrations before planning")
            lines.append("Tools: " + " -> ".join(s.tool for s in example.steps))
            if example.summary:
                lines.append(("Summary: " if guided else "Evidence: ") + example.summary)
        else:
            for step in example.steps:
                if step.note:
                    lines.append(f"# {step.note}")
                lines.append(f"{step.tool}: {_dumps(step.args)}")
                lines.append(f"-> {_dumps(step.result)}")
        final = (f"submit_answer: {_dumps({'answer': example.answer})}" if submit
                 else f"Answer: {example.answer}")
        lines.append(final)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_chat(examples: list[Example], submit: bool = False) -> list[dict]:
    """Earlier conversation turns, in the OpenAI tool-calling message format."""

    msgs: list[dict] = []
    for number, example in enumerate(examples, 1):
        msgs.append({"role": "user", "content": f"Example question: {example.question}"})
        calls = [(step.tool, step.args, step.result, step.note) for step in example.steps]
        if submit:
            calls.append(("submit_answer", {"answer": example.answer},
                          {"accepted": True, "answer": example.answer}, None))
        for index, (tool, args, result, note) in enumerate(calls, 1):
            call_id = f"example{number}_call{index}"
            msgs.append({"role": "assistant", "content": note or "", "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": tool, "arguments": _dumps(args)}}]})
            msgs.append({"role": "tool", "tool_call_id": call_id, "content": _dumps(result)})
        if not submit:
            msgs.append({"role": "assistant", "content": example.answer})
    return msgs


def _dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"))
