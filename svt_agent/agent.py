"""Planner loop: question -> tool calls on the SVT -> (optional) visual verification -> answer."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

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
    cost: dict
    messages: list[dict] = field(default_factory=list)

    def to_json(self, with_messages: bool = False) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "messages"}
        if with_messages:
            d["messages"] = _strip_images(self.messages)
        return d


def run_agent(question: str, svt: SVT, planner, *, verifier=None, frames: FrameSource | None = None,
              prompt_variant: str = "fewshot", verify: bool = True, max_steps: int = 8,
              keep_reasoning: bool = True, frames_per_clip: int = 4,
              crop_side: int = 448) -> AgentResult:
    cost = CostLog()
    tb = ToolBox(svt, cost, frames=frames, verifier=verifier, enable_verify=verify,
                 frames_per_clip=frames_per_clip, crop_side=crop_side)
    msgs: list[dict] = [
        {"role": "system", "content": planner_system(prompt_variant, verify=tb.enable_verify)},
        {"role": "user", "content": question},
    ]
    tools = tb.specs()
    answer, stop = None, "max_steps"
    step = 0
    for step in range(1, max_steps + 1):
        reply = planner.chat(msgs, tools)
        cost.add("planner", getattr(planner, "model", "?"), reply)
        msgs.append(reply.as_message(keep_reasoning))
        if not reply.tool_calls:
            text = reply.content or ""
            # The server's parser missed a tool call the model tried to make.
            if re.search(r"<tool_call>|<function=|\"name\"\s*:\s*\"(query_svt|list_entities|verify)\"",
                         text):
                cost.tool_errors.append({"kind": "unparsed_tool_call", "tool": None,
                                         "arguments": text[:500], "error": "no tool_calls parsed"})
                stop = "unparsed_tool_call"
            else:
                answer, stop = text.strip(), "answered"
            break
        for tc in reply.tool_calls:
            out = tb.call(tc.name, tc.arguments)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out)})
    return AgentResult(question, answer, step, stop, tb.queries, tb.verifications,
                       cost.to_json(), msgs)


def _strip_images(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        if isinstance(m.get("content"), list):
            m = {**m, "content": [p if p.get("type") != "image_url" else
                                  {"type": "image_url", "image_url": {"url": "<omitted>"}}
                                  for p in m["content"]]}
        out.append(m)
    return out
