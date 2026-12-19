"""Compress every compatible demonstration in one request per question and mode."""
from __future__ import annotations

import json
import re
from dataclasses import replace

from .examples import Example, KNOWN_TOOLS, render_system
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


def validate_format(parser, args):
    if args.examples_format != "compressed":
        return
    if not args.examples:
        parser.error("--examples-format compressed requires --examples")
    if args.dynamic_examples or args.example_selector or args.max_examples is not None:
        parser.error("compressed uses every compatible example, remove selection flags and --max-examples")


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
    if examples_format != "compressed":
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


def compress(question: str, examples: list[Example], client, cost: CostLog,
             allow_crops: bool) -> tuple[list[Example], str]:
    """Use only the current question and demonstrations, with full transcripts on failure."""
    if not examples:
        return [], "empty"
    if client is None:
        raise ValueError("compressed format requires a compressor client")
    instruction = INSTRUCTION if allow_crops else INSTRUCTION + " Do not mention crops."
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps({
            "target_question": question,
            "worked_examples": render_system(examples),
        })},
    ]
    from openai import OpenAIError
    try:
        reply = client.chat(messages)
    except (OpenAIError, TimeoutError, ConnectionError) as exc:
        return examples, f"fallback_{type(exc).__name__}"
    cost.add("compressor", client.model, reply)
    try:
        summaries = json.loads(reply.content or "", object_pairs_hook=_unique_keys)
    except ValueError:
        return examples, "fallback_invalid"
    ids = [str(i) for i in range(1, len(examples) + 1)]
    if (reply.tool_calls or reply.finish_reason == "length" or not isinstance(summaries, dict)
            or set(summaries) != set(ids)
            or any(not _valid(summaries[k], e, allow_crops) for k, e in zip(ids, examples))):
        return examples, "fallback_invalid"
    return [replace(e, summary=summaries[k].strip()) for k, e in zip(ids, examples)], "compressed"
