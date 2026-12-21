"""Planner loop: question -> tool calls on the SVT -> (optional) visual verification -> answer."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import examples as ex
from . import compression
from .example_selector import ExampleSelector
from .frames import FrameSource
from .llm import CostLog
from .prompts import planner_system
from .svt import SVT
from .tools import ToolBox


@dataclass
class AgentResult:
    question: str
    answer: str | None
    steps: int
    stop_reason: str                  # "answered" | "max_steps" | "unparsed_tool_call"
    queries: list[dict]
    verifications: list[dict]
    video_inspections: list[dict]
    cost: dict
    messages: list[dict] = field(default_factory=list)
    raw_answer: str | None = None
    examples_used: int = 0
    selection_route: str = "static"
    example_questions: list[str] = field(default_factory=list)
    guided_templates: list[str] = field(default_factory=list)
    compression_info: dict = field(default_factory=dict)

    def to_json(self, with_messages: bool = False) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "messages"}
        if with_messages:
            d["messages"] = _strip_images(self.messages)
        return d


def run_agent(question: str, svt: SVT | None, planner, *, verifier=None,
              frames: FrameSource | None = None,
              prompt_variant: str = "fewshot", verify: bool = True, max_steps: int = 8,
              keep_reasoning: bool = True, frames_per_clip: int = 4,
              crop_side: int = 448, system_prompt: str | None = None,
              answer_choices: list[str] | None = None,
              allow_crops: bool = True,
              max_images_sent: int | None = 15,
              examples: list[ex.Example] | None = None,
              examples_format: str = "system",
              max_examples: int | None = None,
              dynamic_examples: bool = False,
              example_selector: ExampleSelector | None = None,
              compressor=None) -> AgentResult:
    cost = CostLog()
    tb = ToolBox(svt, cost, frames=frames, verifier=verifier, enable_verify=verify,
                 frames_per_clip=frames_per_clip, crop_side=crop_side,
                 enable_crops=allow_crops, max_images_sent=max_images_sent)
    if svt is None and not tb.enable_video:
        raise ValueError("agent needs an SVT or enabled video inspection tools")
    system = system_prompt or planner_system(
        prompt_variant, verify=tb.enable_verify, has_svt=svt is not None,
        has_video=tb.enable_video, svt_mode=svt.mode if svt is not None else "class",
    )
    if answer_choices:
        system += (
            "\n\nFor the final answer, you MUST call submit_answer exactly once. "
            "Select the single canonical label that best answers the question. "
            "Do not finish with a plain-text answer."
        )
    system += (
        f"\n\nYou have at most {max_steps} replies with tool calls. Plan for this and "
        "answer before they run out; if they do, you must answer at once with what you have."
    )
    if not allow_crops:
        system += (
            "\n\nCropping is disabled for this run. All visual tools use full frames; "
            "never request a crop."
        )
    if tb.enable_video and max_images_sent is not None:
        system += (
            f"\n\nA hard runtime budget allows at most {max_images_sent} images. "
            "Every visual result reports used and remaining images. When exhausted, "
            "visual tools disappear, but you may continue reasoning and calling SVT "
            "tools before submitting the best supported answer."
        )
    if examples_format not in ex.FORMATS:
        raise ValueError(f"examples_format must be one of {ex.FORMATS}")
    available = {t["function"]["name"] for t in tb.specs()}
    if max_examples is not None and max_examples < 0:
        raise ValueError("max_examples must be nonnegative")
    if examples_format in compression.FORMATS and (
            dynamic_examples or example_selector is not None or max_examples is not None):
        raise ValueError(f"{examples_format} format requires all compatible examples")
    route = "static"
    if example_selector is not None:
        if dynamic_examples:
            raise ValueError("choose only one example selection policy")
        shown, route = example_selector.select(
            question, ex.usable(examples or [], available), max_examples, cost)
    elif dynamic_examples:
        route = "rules"
        shown = ex.select_dynamic(question, ex.usable(examples or [], available), max_examples)
    else:
        shown = ex.usable(examples or [], available, max_examples)
    if not allow_crops:
        shown = ex.without_crops(shown)
    compression_info = {}
    guided = examples_format == "guided"
    if examples_format in compression.FORMATS:
        shown, route = compression.compress(question, shown, compressor, cost, allow_crops,
                                            guided=guided, diagnostics=compression_info)
    demo: list[dict] = []
    if shown and examples_format != "chat":
        system += "\n\n" + ex.render_system(
            shown, submit=bool(answer_choices), meta=examples_format == "meta",
            compressed=route in ("compressed", "fallback_partial"), guided=guided)
    elif shown:
        system += "\n\n" + ex.CHAT_NOTE
        demo = ex.render_chat(shown, submit=bool(answer_choices))
    msgs: list[dict] = [
        {"role": "system", "content": system},
        *demo,
        {"role": "user", "content": question},
    ]
    answer, raw_answer, stop = None, None, "max_steps"
    step = 0
    for step in range(1, max_steps + 1):
        tools = tb.specs()
        if answer_choices:
            tools.append(_submit_answer_spec(answer_choices))
        tool_names = [t["function"]["name"] for t in tools]
        reply = planner.chat(msgs, tools)
        cost.add("planner", getattr(planner, "model", "?"), reply)
        msgs.append(reply.as_message(keep_reasoning))
        if not reply.tool_calls:
            text = reply.content or ""
            # The server's parser missed a tool call the model tried to make.
            names = "|".join(re.escape(n) for n in tool_names)
            if re.search(rf"<tool_call>|<function=|\"name\"\s*:\s*\"({names})\"", text):
                cost.tool_errors.append({"kind": "unparsed_tool_call", "tool": None,
                                         "arguments": text[:500], "error": "no tool_calls parsed"})
                stop = "unparsed_tool_call"
            else:
                raw_answer = text.strip()
                if answer_choices:
                    cost.tool_errors.append({
                        "kind": "missing_submit_answer", "tool": "submit_answer",
                        "arguments": raw_answer[:500],
                        "error": "final answer must use submit_answer",
                    })
                    stop = "missing_submit_answer"
                    if step < max_steps:
                        msgs.append({
                            "role": "user",
                            "content": "Submit one allowed label using submit_answer now.",
                        })
                        continue
                else:
                    answer, stop = raw_answer, "answered"
            break
        submitted = False
        for tc in reply.tool_calls:
            if tc.name == "submit_answer" and answer_choices:
                raw_answer, answer, error = _parse_submitted_answer(
                    tc.arguments, answer_choices
                )
                if error:
                    cost.tool_errors.append({
                        "kind": "invalid_answer", "tool": tc.name,
                        "arguments": tc.arguments, "error": error,
                    })
                    out = {"error": error, "steps_left": max_steps - step}
                else:
                    out = {"accepted": True, "answer": answer}
                    stop, submitted = "answered", True
                msgs.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(out)})
                if submitted:
                    break
                continue
            out = tb.call(tc.name, tc.arguments)
            # The budget in the system prompt alone did not stop runs from using every
            # step; a countdown next to each result is harder to lose track of.
            if isinstance(out, dict):
                out["steps_left"] = max_steps - step
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out)})
        if submitted:
            break
    if answer is None and stop in ("max_steps", "missing_submit_answer"):
        answer, raw_answer, stop = _final_answer(planner, cost, msgs, answer_choices,
                                                 raw_answer, stop, keep_reasoning)
    return AgentResult(
        question=question, answer=answer, steps=step, stop_reason=stop,
        queries=tb.queries, verifications=tb.verifications,
        video_inspections=tb.video_inspections, cost=cost.to_json(), messages=msgs,
        raw_answer=raw_answer, examples_used=len(shown),
        example_questions=[e.question for e in shown], selection_route=route,
        guided_templates=[e.question for e in shown[:2]] if guided else [],
        compression_info=compression_info,
    )


def _final_answer(planner, cost: CostLog, msgs: list[dict], answer_choices: list[str] | None,
                  raw_answer: str | None, stop: str,
                  keep_reasoning: bool = True) -> tuple[str | None, str | None, str]:
    """Give a run that used up its steps one last turn to answer with what it has.

    Without this, a run that is still gathering evidence at the step limit scores as
    unanswered even when it had found the answer. The stop reason "forced_answer" keeps
    these runs separable from ones that answered on their own.
    """

    if answer_choices:
        tools = [_submit_answer_spec(answer_choices)]
        ask = ("You have no steps left. Call submit_answer now with the allowed label best "
               "supported by the evidence so far. Make no other tool call.")
    else:
        tools = None
        ask = ("You have no steps left. Reply now with a short plain-text answer based on the "
               "evidence so far, and no tool call.")
    msgs.append({"role": "user", "content": ask})
    for attempt in range(2):  # one retry, since a refused label is easy to correct
        reply = planner.chat(msgs, tools)
        cost.add("planner", getattr(planner, "model", "?"), reply)
        msgs.append(reply.as_message(keep_reasoning))
        if not answer_choices:
            text = (reply.content or "").strip()
            return (text or None), (text or raw_answer), ("forced_answer" if text else stop)
        error = "call submit_answer with one allowed label"
        for tc in reply.tool_calls:
            if tc.name != "submit_answer":
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(
                    {"error": "no steps left; only submit_answer is available"})})
                continue
            raw, answer, error = _parse_submitted_answer(tc.arguments, answer_choices)
            msgs.append({"role": "tool", "tool_call_id": tc.id,
                         "content": json.dumps({"error": error} if error else
                                               {"accepted": True, "answer": answer})})
            if error:
                cost.tool_errors.append({"kind": "invalid_answer", "tool": tc.name,
                                         "arguments": tc.arguments, "error": error})
                raw_answer = raw or raw_answer
                break
            return answer, raw, "forced_answer"
        else:
            raw_answer = (reply.content or "").strip() or raw_answer
        if attempt == 0:
            msgs.append({"role": "user", "content": f"Not accepted: {error}. Call "
                         "submit_answer once more with exactly one allowed label."})
    return None, raw_answer, stop


def _submit_answer_spec(answer_choices: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": "submit_answer",
        "description": "Submit one canonical answer label and end the task.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string", "enum": answer_choices}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    }}


def _parse_submitted_answer(
    arguments: str, answer_choices: list[str]
) -> tuple[str | None, str | None, str | None]:
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError as error:
        return None, None, f"submit_answer arguments are not valid JSON: {error}"
    if not isinstance(args, dict) or not isinstance(args.get("answer"), str):
        return None, None, "submit_answer requires one string field named 'answer'"
    raw = args["answer"].strip()
    canonical = {choice.casefold(): choice for choice in answer_choices}.get(raw.casefold())
    if canonical is None:
        return raw, None, f"answer must be one of: {answer_choices}"
    return raw, canonical, None


def _strip_images(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        if isinstance(m.get("content"), list):
            m = {**m, "content": [p if p.get("type") != "image_url" else
                                  {"type": "image_url", "image_url": {"url": "<omitted>"}}
                                  for p in m["content"]]}
        out.append(m)
    return out
