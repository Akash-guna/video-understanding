"""Compress the fixed demonstration library before any evaluation questions run."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

from .examples import Example, KNOWN_TOOLS, render_system, without_crops
from .llm import CostLog, OpenAIChat, QWEN_INSTRUCT

INSTRUCTION = (
    "Summarize the supplied worked video example in one plain sentence of at most 28 words. "
    "Describe the retrieval strategy and decisive observation supporting the supplied answer. "
    "Keep essential counts and temporal order. Distinguish candidate matches from visual "
    "confirmation. Use only supplied facts. Omit tool names, JSON, labels and commentary. "
    "The original question, tool sequence and final answer will be printed separately."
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


def prepare(examples: list[Example], base_url: str, model: str, allow_crops: bool,
            cache: Path | None = None, resume: bool = False) -> tuple[list[Example], dict]:
    """Cache by actual compressor inputs, including their order and crop policy."""
    if not allow_crops:
        examples = without_crops(examples)
    instruction = INSTRUCTION if allow_crops else INSTRUCTION + " Do not mention crops."
    inputs = [render_system([e]) for e in examples]
    signature = hashlib.sha256(json.dumps([model, instruction, inputs]).encode()).hexdigest()
    if cache and cache.exists():
        data = json.loads(cache.read_text())
        summaries = data["summaries"]
        if (data["signature"] != signature or not isinstance(summaries, list)
                or len(summaries) != len(examples)
                or any(not _valid(s, e, allow_crops) for s, e in zip(summaries, examples))):
            raise ValueError("incompatible compression cache, use another output directory")
        cost = data["cost"]
    else:
        if resume:
            raise ValueError("existing results lack their compression cache, use another output directory")
        client = OpenAIChat(base_url, model, thinking=False, max_tokens=96,
                            sampling=dict(QWEN_INSTRUCT, temperature=0.0, repetition_penalty=1.0))
        log = CostLog()
        summaries = []
        for i, (example, source) in enumerate(zip(examples, inputs), 1):
            for attempt in range(2):
                prompt = instruction + (" Use fewer than 15 words." if attempt else "")
                reply = client.chat([{"role": "system", "content": prompt},
                                     {"role": "user", "content": source}])
                log.add("compressor", model, reply)
                text = (reply.content or "").strip()
                if (not reply.tool_calls and reply.finish_reason != "length"
                        and _valid(text, example, allow_crops)):
                    summaries.append(text)
                    break
            else:
                raise ValueError(f"could not compress example {i}, evaluation has not started")
        cost = log.summary()["compressor"]
        cost["total_tokens"] = cost["prompt_tokens"] + cost["completion_tokens"]
        if cache:
            data = {"signature": signature, "summaries": summaries, "cost": cost,
                    "preview": render_system([replace(e, summary=s) for e, s in
                                              zip(examples, summaries)], submit=True, compressed=True)}
            temp = cache.with_suffix(".tmp")
            temp.write_text(json.dumps(data, indent=2))
            temp.replace(cache)
    compressed = [replace(e, summary=s) for e, s in zip(examples, summaries)]
    return compressed, cost
