"""Chat clients: a vLLM (OpenAI-compatible) client and a scripted fake for tests.

Both return the same `Reply`, so the agent loop never touches SDK types.
Every call is recorded in a `CostLog`: tokens, images, latency, role.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

# Sampling defaults from the Qwen3.8 model card.
QWEN_THINKING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                     presence_penalty=0.0, repetition_penalty=1.0)
QWEN_INSTRUCT = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                     presence_penalty=1.5, repetition_penalty=1.0)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, exactly as the model produced it


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    finish_reason: str | None = None
    reasoning_tokens: int | None = None  # subset of completion tokens, if reported

    def as_message(self, keep_reasoning: bool = True) -> dict:
        m: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            m["tool_calls"] = [{"id": t.id, "type": "function",
                                "function": {"name": t.name, "arguments": t.arguments}}
                               for t in self.tool_calls]
        if keep_reasoning and self.reasoning:
            m["reasoning_content"] = self.reasoning  # Qwen3.8 preserve_thinking reads this
        return m


@dataclass
class CallRecord:
    role: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    n_images: int
    latency_s: float
    n_tool_calls: int
    full_frame_images: int = 0
    cropped_images: int = 0
    image_pixels_sent: int = 0
    reasoning_tokens: int | None = None


class CostLog:
    def __init__(self):
        self.calls: list[CallRecord] = []
        self.tool_errors: list[dict] = []
        self.svt_calls = 0

    def add(self, role: str, model: str, reply: Reply, n_images: int = 0,
            full_frame_images: int = 0, cropped_images: int = 0,
            image_pixels_sent: int = 0):
        self.calls.append(CallRecord(role, model, reply.prompt_tokens, reply.completion_tokens,
                                     n_images, round(reply.latency_s, 3), len(reply.tool_calls),
                                     full_frame_images, cropped_images, image_pixels_sent,
                                     reply.reasoning_tokens))

    def summary(self) -> dict:
        out: dict = {
            "llm_calls": len(self.calls),
            "tool_errors": len(self.tool_errors),
            "svt_calls": self.svt_calls,
        }
        for role in sorted({c.role for c in self.calls}):
            cs = [c for c in self.calls if c.role == role]
            out[role] = {
                "calls": len(cs),
                "prompt_tokens": sum(c.prompt_tokens for c in cs),
                "completion_tokens": sum(c.completion_tokens for c in cs),
                "images": sum(c.n_images for c in cs),
                "full_frame_images": sum(c.full_frame_images for c in cs),
                "cropped_images": sum(c.cropped_images for c in cs),
                "image_pixels_sent": sum(c.image_pixels_sent for c in cs),
                "latency_s": round(sum(c.latency_s for c in cs), 2),
            }
        return out

    def to_json(self) -> dict:
        return {"summary": self.summary(), "calls": [asdict(c) for c in self.calls],
                "tool_errors": self.tool_errors}


class OpenAIChat:
    """Client for a vLLM server started with --enable-auto-tool-choice."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY",
                 thinking: bool = False, reasoning_effort: str | None = None,
                 max_tokens: int = 4096, timeout: float = 600.0, sampling: dict | None = None,
                 extra_body: dict | None = None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.sampling = dict(sampling or (QWEN_THINKING if thinking else QWEN_INSTRUCT))
        self.extra_body = extra_body or {}

    def chat(self, messages: list[dict], tools: list[dict] | None = None, *,
             response_format: dict | None = None) -> Reply:
        s = dict(self.sampling)
        extra = {"top_k": s.pop("top_k"), "min_p": s.pop("min_p"),
                 "repetition_penalty": s.pop("repetition_penalty"),
                 "chat_template_kwargs": {"enable_thinking": self.thinking}}
        extra.update(self.extra_body)
        kw = dict(model=self.model, messages=messages, max_tokens=self.max_tokens,
                  extra_body=extra, **s)
        if response_format is not None:
            kw["response_format"] = response_format
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        if self.thinking and self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(**kw)
        dt = time.perf_counter() - t0
        msg = r.choices[0].message
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments or "{}")
                 for tc in (msg.tool_calls or [])]
        u = r.usage
        details = getattr(u, "completion_tokens_details", None)
        return Reply(msg.content, calls, reasoning,
                     u.prompt_tokens if u else 0, u.completion_tokens if u else 0,
                     dt, r.choices[0].finish_reason, getattr(details, "reasoning_tokens", None))


class ScriptedChat:
    """Fake model for tests and dry runs.

    `script` is either a list of Replies (returned in order) or a function
    (messages, tools) -> Reply.
    """

    def __init__(self, script: list[Reply] | Callable[[list[dict], list | None], Reply],
                 model: str = "scripted"):
        self.script, self.model, self._i = script, model, 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None, *,
             response_format: dict | None = None) -> Reply:
        if callable(self.script):
            r = self.script(messages, tools)
        else:
            r = self.script[self._i]
            self._i += 1
        # rough token count so the cost log is not all zeros
        text = re.sub(r'data:image/[^"]+', "", json.dumps(messages))
        r.prompt_tokens = r.prompt_tokens or len(text) // 4
        r.completion_tokens = r.completion_tokens or len(json.dumps(r.as_message())) // 4
        return r
