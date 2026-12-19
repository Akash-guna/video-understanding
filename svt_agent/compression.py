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
    "using exactly the example IDs in the required JSON schema."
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
    "IDs. summaries maps every ID to its plain text summary. For the two full examples "
    "use empty strings. Use the original 1-based example numbers."
)


def validate_format(parser, args):
    if args.examples_format not in FORMATS:
        return
    if not args.examples:
        parser.error(f"--examples-format {args.examples_format} requires --examples")
    if args.dynamic_examples or args.example_selector or args.max_examples is not None:
        parser.error("remove selection flags and --max-examples to use all compatible examples")


def response_format(n: int, guided: bool) -> dict:
    """Constrain IDs to the compatible demonstrations for this mode."""
    def obj(properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    ids = list(range(1, n + 1))
    schema = obj({str(i): {"type": "string"} for i in ids})
    if guided:
        schema = obj({
            "full": {"type": "array", "items": {"type": "integer", "enum": ids},
                     "minItems": 2, "maxItems": 2},
            "summaries": schema,
        })
    return {"type": "json_schema", "json_schema": {
        "name": "demonstrations", "strict": True, "schema": schema}}


def _check(text, example, allow_crops):
    """Return normalized text or a specific rejection reason."""
    if not isinstance(text, str):
        return None, "not_string"
    text = " ".join(text.split())
    if not text or text in ("...", "…"):
        return None, "empty"
    if len(text) == 1:
        return None, "no_evidence"
    if any(mark in text for mark in ("<|", "<tool_call", "<function=", "```")):
        return None, "markup"
    if not allow_crops and re.search(r"\bcrop\w*", text, re.I):
        return None, "crop_disabled"
    # Ordinary verbs like 'verify' are legitimate prose. Flag explicit tool references.
    for tool in KNOWN_TOOLS - example.tools:
        pattern = rf"\b{tool}\b"
        if "_" not in tool:
            pattern += r"\s*[({:]"
        if re.search(pattern, text, re.I):
            return None, "unsupported_tool"
    short = replace(example, summary=text)
    if len(render_system([short], compressed=True)) >= len(render_system([example])):
        return None, "not_shorter"
    return text, None


def make_compressor(examples_format, base_url, model):
    if examples_format not in FORMATS:
        return None
    client = OpenAIChat(base_url, model, thinking=False, max_tokens=512, timeout=60,
                        sampling=dict(QWEN_INSTRUCT, temperature=0.0, repetition_penalty=1.0))
    client.client = client.client.with_options(max_retries=0)
    return client


def _unique_keys(pairs):
    # A duplicate invalidates only its own field. Never silently use the last value.
    result = {}
    for key, value in pairs:
        result[key] = _DUPLICATE if key in result else value
    return result


_DUPLICATE = object()


def _rank(question, examples, full):
    if (isinstance(full, list) and len(full) == 2 and full[0] != full[1]
            and all(type(i) is int and 1 <= i <= len(examples) for i in full)):
        return full, None
    remaining = dict(enumerate(examples, 1))
    ranked = []
    for _ in range(2):
        best = select_dynamic(question, list(remaining.values()), 1)[0]
        index = next(i for i, e in remaining.items() if e is best)
        ranked.append(index)
        del remaining[index]
    return ranked, "invalid_ranking"


def compress(question: str, examples: list[Example], client, cost: CostLog,
             allow_crops: bool, *, guided: bool = False,
             diagnostics: dict | None = None) -> tuple[list[Example], str]:
    """Keep valid summaries and handle each invalid example independently."""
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
    info = diagnostics if diagnostics is not None else {}
    reasons = {}
    info.update(rejections=reasons, accepted_ids=[], requested=len(examples) - (2 if guided else 0))
    data = {}
    failure = None
    try:
        reply = client.chat(messages, response_format=response_format(len(examples), guided))
    except (OpenAIError, TimeoutError, ConnectionError) as exc:
        failure = f"fallback_{type(exc).__name__}"
        reasons["response"] = type(exc).__name__
        info["request_error"] = str(exc)[:500]
    else:
        cost.add("compressor", client.model, reply)
        info.update(raw_response=reply.content, finish_reason=reply.finish_reason)
        if reply.tool_calls:
            reasons["response"] = "unexpected_tool_calls"
        elif reply.finish_reason == "length":
            reasons["response"] = "truncated"
        else:
            try:
                parsed = json.loads(reply.content or "", object_pairs_hook=_unique_keys)
                if isinstance(parsed, dict):
                    data = parsed
                else:
                    reasons["response"] = "not_object"
            except ValueError:
                reasons["response"] = "invalid_json"
        if "response" in reasons:
            failure = "fallback_invalid"

    full = []
    summaries = data
    if guided:
        full, problem = _rank(question, examples, data.get("full"))
        info["full_ids"] = full
        if problem and not failure:
            reasons["full"] = problem
            failure = "fallback_ranking"
        summaries = data.get("summaries", {})
        if not isinstance(summaries, dict):
            summaries = {}
    ordered = [examples[i - 1] for i in full]
    for i, example in enumerate(examples, 1):
        if i in full:
            continue
        key = str(i)
        if key not in summaries:
            text, reason = None, "missing"
        elif summaries[key] is _DUPLICATE:
            text, reason = None, "duplicate_id"
        else:
            text, reason = _check(summaries[key], example, allow_crops)
        if reason:
            if "response" not in reasons:
                reasons[key] = reason
            if guided:
                text, _ = _check(example.note, example, allow_crops)
        else:
            info["accepted_ids"].append(i)
        ordered.append(replace(example, summary=text))

    if failure:
        return ordered, failure
    if guided:
        return ordered, "fallback_summary" if reasons else "guided"
    if reasons:
        return ordered, "fallback_partial" if info["accepted_ids"] else "fallback_invalid"
    return ordered, "compressed"
