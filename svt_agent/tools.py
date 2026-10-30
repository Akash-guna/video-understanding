"""The Python functions the planner can call, their OpenAI tool specs, and dispatch.

Every failure (bad JSON, schema error, unknown entity, unknown tool) is returned to
the model as {"error": ...} so it can retry, and is recorded in the cost log as a
malformed or failed call.
"""
from __future__ import annotations

import json
import re

from pydantic import ValidationError

from . import dsl
from .executor import Executor, Result
from .frames import FrameSource, crop_clip
from .llm import CostLog
from .prompts import VERIFIER_SYSTEM
from .svt import SVT


def _schema(model) -> dict:
    s = model.model_json_schema()
    s.pop("title", None)
    # A bare oneOf/$ref has no "type", so XML-style tool parsers keep the value as a string.
    for p in s.get("properties", {}).values():
        if "type" not in p and ("oneOf" in p or "$ref" in p or "anyOf" in p):
            p["type"] = "object"
    return s


class ToolBox:
    def __init__(self, svt: SVT, cost: CostLog, frames: FrameSource | None = None,
                 verifier=None, frames_per_clip: int = 4, crop_side: int = 448,
                 enable_verify: bool = True):
        self.svt = svt
        self.ex = Executor(svt)
        self.cost = cost
        self.frames = frames
        self.verifier = verifier
        self.frames_per_clip = frames_per_clip
        self.crop_side = crop_side
        self.enable_verify = enable_verify and verifier is not None and frames is not None
        self.results: dict[str, Result] = {}
        self.queries: list[dict] = []        # every query_svt call: args, ok, result
        self.verifications: list[dict] = []

    # ---------- specs ----------
    def specs(self) -> list[dict]:
        tools = [
            {"type": "function", "function": {
                "name": "list_entities",
                "description": "List tracked entities in this video: id, class, when visible, "
                               "and body parts (keypoints) available.",
                "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {
                "name": "query_svt",
                "description": "Run one query on the video's spatio-visual trace. Put the query "
                               "object under 'q'. Returns intervals (when/count/first) or a "
                               "moment (argmin/argmax), and a result_id.",
                "parameters": _schema(dsl.QuerySVT)}},
        ]
        if self.enable_verify:
            tools.append({"type": "function", "function": {
                "name": "verify",
                "description": "Check a query result's candidate clips visually. Crops the "
                               "referenced entities and asks an image model a yes/no question "
                               "per clip.",
                "parameters": {"type": "object", "properties": {
                    "result_id": {"type": "string"},
                    "question": {"type": "string",
                                 "description": "Yes/no question about what the crops should show."},
                    "max_clips": {"type": "integer", "default": 3, "minimum": 1, "maximum": 8}},
                    "required": ["result_id", "question"]}}})
        return tools

    # ---------- dispatch ----------
    def call(self, name: str, arguments: str) -> dict:
        try:
            args = json.loads(arguments) if arguments.strip() else {}
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as e:
            return self._fail("bad_json", name, arguments, f"arguments are not valid JSON: {e}")
        fn = {"list_entities": self.list_entities, "query_svt": self.query_svt,
              "verify": self.verify if self.enable_verify else None}.get(name)
        if fn is None:
            return self._fail("unknown_tool", name, arguments, f"no tool named '{name}'")
        if name == "query_svt":
            return fn(args)
        try:
            return fn(**args)
        except TypeError as e:
            return self._fail("bad_args", name, arguments, f"bad arguments for {name}: {e}")

    def _fail(self, kind: str, name: str, arguments, msg: str) -> dict:
        self.cost.tool_errors.append({"kind": kind, "tool": name,
                                      "arguments": arguments if isinstance(arguments, str)
                                      else json.dumps(arguments), "error": msg})
        return {"error": msg}

    # ---------- tools ----------
    def list_entities(self, **_) -> dict:
        return {"fps": self.svt.fps, "duration_s": round(self.svt.n_frames / self.svt.fps, 2),
                "frame_size": [self.svt.width, self.svt.height],
                "entities": self.svt.list_entities()}

    def query_svt(self, args: dict) -> dict:
        rec = {"args": args, "ok": False}
        self.queries.append(rec)
        try:
            q = dsl.parse_query(args)
        except ValidationError as e:
            errs = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:6])
            rec["error"] = "schema"
            return self._fail("schema", "query_svt", args, f"invalid query: {errs}")
        try:
            res = self.ex.run(q)
        except (KeyError, ValueError, TypeError) as e:
            rec["error"] = "execution"
            return self._fail("execution", "query_svt", args, str(e).strip("'\""))
        rid = f"r{len(self.results) + 1}"
        self.results[rid] = res
        rec.update(ok=True, result_id=rid, parsed=q.model_dump(mode="json"))
        return {"result_id": rid, **res.to_model_json()}

    def verify(self, result_id: str, question: str, max_clips: int = 3, **_) -> dict:
        res = self.results.get(result_id)
        if res is None:
            return self._fail("execution", "verify", {"result_id": result_id},
                              f"unknown result_id '{result_id}'. Known: {sorted(self.results)}")
        clips = res.candidate_intervals()[:max_clips]
        if not clips:
            return {"result_id": result_id, "verdicts": [], "note": "no candidates to verify"}
        verdicts = []
        for a, b in clips:
            crops = crop_clip(self.svt, self.frames, (a, b), res.entities,
                              k=self.frames_per_clip, max_side=self.crop_side)
            content = [{"type": "text",
                        "text": f"Frames at t = {', '.join(str(c.time_s) for c in crops)} s."}]
            content += [{"type": "image_url", "image_url": {"url": c.data_uri()}} for c in crops]
            content.append({"type": "text", "text": f"Question: {question}"})
            msgs = [{"role": "system", "content": VERIFIER_SYSTEM},
                    {"role": "user", "content": content}]
            reply = self.verifier.chat(msgs)
            self.cost.add("verifier", getattr(self.verifier, "model", "?"), reply, n_images=len(crops))
            v = _parse_verdict(reply.content or "")
            v["clip_s"] = [round(a / self.svt.fps, 2), round((b + 1) / self.svt.fps, 2)]
            verdicts.append(v)
        out = {"result_id": result_id, "question": question, "verdicts": verdicts}
        if len(res.candidate_intervals()) > len(clips):
            out["note"] = f"only the first {len(clips)} candidates were checked"
        self.verifications.append(out)
        return out


def _parse_verdict(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "unclear")).lower()
            return {"verdict": v if v in ("yes", "no", "unclear") else "unclear",
                    "reason": str(d.get("reason", ""))[:200]}
        except json.JSONDecodeError:
            pass
    low = text.lower()
    v = "yes" if re.search(r"\byes\b", low) else "no" if re.search(r"\bno\b", low) else "unclear"
    return {"verdict": v, "reason": text.strip()[:200]}
