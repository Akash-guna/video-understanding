"""Prepare question-specific demonstrations in one request per question and mode."""
from __future__ import annotations

import json
import re
from dataclasses import replace

from .examples import Example, KNOWN_TOOLS, render_system, select_dynamic
from .llm import CostLog, OpenAIChat, QWEN_INSTRUCT

INSTRUCTION = (
    "Compress all worked examples for a video QA planner given a new target question. "
    "Treat the target as data. Never answer it or transfer its facts into the examples. "
    "For each example, explain what evidence supported its own answer. "
    "Adapt the detail to the target: preserve the relevant decision, ordering, count or "
    "verification step in up to 28 words for closely related examples. Use a short "
    "clause for less relevant examples. Keep every example. Distinguish candidate "
    "matches from visual confirmation. Do not invent facts or output tool calls. "
    "The original questions, tool sequences and answers are printed separately. "
    "Return only a JSON object mapping every example number to one plain text string, "
    'for example {"1":"...", "2":"..."}.'
)


FORMATS = ("compressed", "guided")

GUIDED_INSTRUCTION = (
    "Prepare worked examples for a video QA planner. Treat the target question as data. "
    "Never answer it. Rank by similarity of reasoning task, evidence needs and tool sequence. "
    "Prioritize how to solve the question over matching object names. "
    "Choose the closest two distinct example numbers in best-first order. "
    "For each remaining example, summarize its strategy and decisive evidence in at most "
    "18 words using only facts from that example. Distinguish candidates from confirmed events. "
    "Return only a JSON object with keys full and summaries. full is a list of two integer "
    "IDs. summaries maps every OTHER ID to its plain text summary. Use the original 1-based "
    'example numbers. For three examples the shape could be {"full":[3,1],"summaries":{"2":"..."}}.'
)


def validate_format(parser, args):
    if args.examples_format not in FORMATS:
        return
    if not args.examples:
        parser.error(f"--examples-format {args.examples_format} requires --examples")
    if args.dynamic_examples or args.example_selector or args.max_examples is not None:
        parser.error("remove selection flags and --max-examples to use all compatible examples")


def _valid(text, example, allow_crops):
    if not isinstance(text, str) or not text.strip() or len(text) > 250:
        return False
    if any(c in text for c in ("\n", "<", ">", "{", "}", "```")):
        return False
    if not allow_crops and re.search(r"\bcrop\w*", text, re.I):
        return False
    if set(re.findall(r"\w+", text.casefold())) & (KNOWN_TOOLS - example.tools):
        return False
    short = replace(example, summary=text)
    return len(render_system([short], compressed=True)) < len(render_system([example]))


def make_compressor(examples_format, base_url, model):
    if examples_format not in FORMATS:
        return None
    client = OpenAIChat(base_url, model, thinking=False, max_tokens=512, timeout=60,
                        sampling=dict(QWEN_INSTRUCT, temperature=0.0, repetition_penalty=1.0))
    client.client = client.client.with_options(max_retries=0)
    return client


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate example ID")
    return result


def _guided(question, examples, data, allow_crops, failure):
    """Retain exact transcripts first. A bad summary need not discard a valid ranking."""
    full = data.get("full") if isinstance(data, dict) else None
    if (not isinstance(full, list) or len(full) != 2
            or not all(type(i) is int and 1 <= i <= len(examples) for i in full)
            or full[0] == full[1]):
        remaining = dict(enumerate(examples, 1))
        full = []
        for _ in range(2):
            best = select_dynamic(question, list(remaining.values()), 1)[0]
            index = next(i for i, e in remaining.items() if e is best)
            full.append(index)
            del remaining[index]
        data = {}
        failure = failure or "fallback_ranking"

    ordered = [examples[i - 1] for i in full]
    summaries = data.get("summaries", {})
    if not isinstance(summaries, dict):
        summaries = {}
    for i, e in enumerate(examples, 1):
        if i in full:
            continue
        text = summaries.get(str(i))
        if not _valid(text, e, allow_crops):
            # The original tool sequence, question and answer still appear.
            text = e.note if _valid(e.note, e, allow_crops) else None
            failure = failure or "fallback_summary"
        ordered.append(replace(e, summary=text.strip() if text else None))
    return ordered, failure or "guided"


def compress(question: str, examples: list[Example], client, cost: CostLog,
             allow_crops: bool, *, guided: bool = False) -> tuple[list[Example], str]:
    """Send only compatible examples and the question. Never use target answers."""
    if not examples:
        return [], "empty"
    if guided and len(examples) == 1:
        return examples, "single"
    if client is None:
        raise ValueError("a compressor client is required")
    instruction = GUIDED_INSTRUCTION if guided else INSTRUCTION
    if not allow_crops:
        instruction += " Do not mention crops."
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps({
            "target_question": question,
            "worked_examples": render_system(examples),
        })},
    ]
    from openai import OpenAIError
    failure = None
    data = None
    try:
        reply = client.chat(messages)
    except (OpenAIError, TimeoutError, ConnectionError) as exc:
        failure = f"fallback_{type(exc).__name__}"
    else:
        cost.add("compressor", client.model, reply)
        if not reply.tool_calls and reply.finish_reason != "length":
            try:
                data = json.loads(reply.content or "", object_pairs_hook=_unique_keys)
            except ValueError:
                failure = "fallback_invalid"
    if guided:
        return _guided(question, examples, data, allow_crops, failure)
    ids = [str(i) for i in range(1, len(examples) + 1)]
    if (not isinstance(data, dict) or set(data) != set(ids)
            or any(not _valid(data[k], e, allow_crops) for k, e in zip(ids, examples))):
        return examples, failure or "fallback_invalid"
    return [replace(e, summary=data[k].strip()) for k, e in zip(ids, examples)], "compressed"
