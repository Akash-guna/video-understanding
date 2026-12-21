"""Typed query DSL over the SVT.

The planner LLM writes these as the JSON arguments of the `query_svt` tool.
Pydantic validates them before anything runs, so a malformed query becomes an
error message the model can read and fix instead of a crash.

Three layers:
  Signal    — a per-frame number: distance, iou, speed, in_region
  Condition — a per-frame boolean: lt / gt on a signal, combined with and / or / not
  Query     — what to return: when (intervals), count, first, argmin, argmax

Example (the proposal's ARGMIN_OVER_TIME(DISTANCE(...))):
  {"query": "argmin",
   "signal": {"op": "distance",
              "a": {"entity": "person_1", "part": "right_wrist"},
              "b": {"entity": "ball_1"}}}
"""
from __future__ import annotations

import json
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Ref(_Strict):
    """A class or tracked entity, optionally narrowed to one body part."""
    entity: str = Field(
        description=("Selector returned by list_entities: a class such as 'person' in "
                     "class mode, or an id such as 'person_1' in tracked mode.")
    )
    part: Optional[str] = Field(
        default=None,
        description="Keypoint name such as 'right_wrist'. Omit to use the whole box.",
    )


# ---------------- signals ----------------
class Distance(_Strict):
    op: Literal["distance"]
    a: Ref
    b: Ref
    to_box_edge: bool = Field(
        default=True,
        description="If true and b has no part, measure to the nearest edge of b's box "
                    "(0 when inside). If false, measure centre to centre.",
    )
    normalize: Literal["pixels", "person_height"] = Field(
        default="pixels",
        description="'person_height' divides by the box height of a (or b) if it is a person, "
                    "which makes thresholds scale-free.",
    )


class IoU(_Strict):
    op: Literal["iou"]
    a: Ref
    b: Ref


class Speed(_Strict):
    op: Literal["speed"]
    a: Ref
    unit: Literal["px_per_s", "person_heights_per_s"] = "px_per_s"


class InRegion(_Strict):
    op: Literal["in_region"]
    a: Ref
    region: list[float] = Field(
        min_length=4, max_length=4,
        description="[x1, y1, x2, y2] as fractions of frame width/height (0..1).",
    )


Signal = Annotated[Union[Distance, IoU, Speed, InRegion], Field(discriminator="op")]


# ---------------- conditions ----------------
class Compare(_Strict):
    op: Literal["lt", "gt"]
    signal: Signal
    value: float


class And(_Strict):
    op: Literal["and"]
    args: list["Condition"] = Field(min_length=2)


class Or(_Strict):
    op: Literal["or"]
    args: list["Condition"] = Field(min_length=2)


class Not(_Strict):
    op: Literal["not"]
    arg: "Condition"


class Present(_Strict):
    op: Literal["present"]
    a: Ref


Condition = Annotated[Union[Compare, And, Or, Not, Present], Field(discriminator="op")]
And.model_rebuild()
Or.model_rebuild()
Not.model_rebuild()


# ---------------- queries ----------------
class _Windowed(_Strict):
    window_s: Optional[list[Optional[float]]] = Field(
        default=None, min_length=2, max_length=2,
        description="[start_s, end_s] to restrict the search; use null for an open end.",
    )


class _Eventful(_Windowed):
    condition: Condition
    min_duration_s: float = Field(default=0.0, ge=0, description="Drop events shorter than this.")
    merge_gap_s: float = Field(default=0.3, ge=0, description="Merge events separated by less than this.")


class When(_Eventful):
    query: Literal["when"]


class Count(_Eventful):
    query: Literal["count"]


class First(_Eventful):
    query: Literal["first"]


class ArgMin(_Windowed):
    query: Literal["argmin"]
    signal: Signal


class ArgMax(_Windowed):
    query: Literal["argmax"]
    signal: Signal


class QuerySVT(BaseModel):
    """The `query_svt` tool's arguments: one query, wrapped so the schema has a single root."""
    model_config = ConfigDict(extra="forbid")
    q: Annotated[Union[When, Count, First, ArgMin, ArgMax], Field(discriminator="query")]

    @model_validator(mode="before")
    @classmethod
    def _accept_bare(cls, data):
        # Models often drop the wrapper and send the query object itself. Accept both.
        if isinstance(data, dict) and "q" not in data and "query" in data:
            return {"q": data}
        # XML-style tool parsers (qwen3_coder) can pass the nested query as a JSON string.
        if isinstance(data, dict) and isinstance(data.get("q"), str):
            try:
                return {**data, "q": json.loads(data["q"])}
            except json.JSONDecodeError:
                pass  # leave it to the schema error
        return data


def parse_query(args: dict) -> QuerySVT:
    return QuerySVT.model_validate(args)


def _compact_ref(value: str) -> dict:
    """Turn ``person.right_wrist`` into the private executor representation."""

    if not isinstance(value, str) or not value:
        raise ValueError("entity references must be non-empty strings")
    if "." in value:
        entity, part = value.rsplit(".", 1)
        if not entity or not part:
            raise ValueError(f"invalid entity reference '{value}'")
        return {"entity": entity, "part": part}
    return {"entity": value}


SIGNAL_HELP = ('a signal is {"op":OP,...} with OP one of distance, iou, speed, in_region, '
               'e.g. {"op":"distance","a":"person.right_wrist","b":"cup"}')
CONDITION_HELP = ('a condition is {"op":OP,...} with OP one of present, lt, gt, and, or, not, '
                  'e.g. {"op":"lt","value":0.1,"signal":{"op":"distance",'
                  '"a":"person.right_wrist","b":"cup"}} or {"op":"present","entity":"cup"}')


def _decoded(value):
    """Models sometimes send a nested object as a JSON string; accept it."""

    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            # raw_decode tolerates trailing text, such as an extra closing brace.
            return json.JSONDecoder().raw_decode(value.strip())[0]
        except json.JSONDecodeError as error:
            raise ValueError(
                f"the object was sent as a string that is not valid JSON ({error.msg} at "
                f"character {error.pos}); send it as a JSON object, not a string"
            ) from error
    return value


def _unknown_op(kind: str, op, help_text: str) -> ValueError:
    found = "is missing \"op\"" if op is None else f"has unknown op '{op}'"
    return ValueError(f"{kind} {found}; {help_text}")


def _compact_signal(value: dict) -> dict:
    value = _decoded(value)
    if not isinstance(value, dict):
        raise ValueError(f"signal must be an object; {SIGNAL_HELP}")
    op = value.get("op")
    out = {"op": op}
    if op in ("distance", "iou"):
        out.update(a=_compact_ref(value.get("a")), b=_compact_ref(value.get("b")))
        if op == "distance":
            if "normalize" in value:
                out["normalize"] = value["normalize"]
            if "to_box_edge" in value:
                out["to_box_edge"] = value["to_box_edge"]
    elif op == "speed":
        out["a"] = _compact_ref(value.get("a"))
        if "unit" in value:
            out["unit"] = value["unit"]
    elif op == "in_region":
        out.update(a=_compact_ref(value.get("a")), region=value.get("region"))
    else:
        raise _unknown_op("signal", op, SIGNAL_HELP)
    return out


def _compact_condition(value: dict) -> dict:
    value = _decoded(value)
    if not isinstance(value, dict):
        raise ValueError(f"condition must be an object; {CONDITION_HELP}")
    op = value.get("op")
    if op == "present":
        return {"op": op, "a": _compact_ref(value.get("entity"))}
    if op in ("lt", "gt"):
        return {"op": op, "value": value.get("value"),
                "signal": _compact_signal(value.get("signal"))}
    if op in ("and", "or"):
        return {"op": op, "args": [_compact_condition(item) for item in value.get("args", [])]}
    if op == "not":
        return {"op": op, "arg": _compact_condition(value.get("arg"))}
    if op in ("distance", "iou", "speed", "in_region"):
        raise ValueError(
            f"'{op}' is a signal, not a condition: compare it with a threshold, e.g. "
            f'{{"op":"lt","value":0.1,"signal":{{"op":"{op}",...}}}}; {CONDITION_HELP}'
        )
    raise _unknown_op("condition", op, CONDITION_HELP)


def parse_compact_query(args: dict) -> QuerySVT:
    """Parse the small model-facing DSL into the private typed executor DSL."""

    if not isinstance(args, dict):
        raise ValueError("query must be an object")
    kind = args.get("query")
    out: dict = {"query": kind}
    if kind in ("when", "count", "first"):
        out["condition"] = _compact_condition(args.get("condition"))
        if "min_duration" in args:
            out["min_duration_s"] = args["min_duration"]
        if "merge_gap" in args:
            out["merge_gap_s"] = args["merge_gap"]
    elif kind in ("argmin", "argmax"):
        out["signal"] = _compact_signal(args.get("signal"))
    else:
        raise ValueError(f"unknown query '{kind}'")
    if "window" in args:
        out["window_s"] = args["window"]
    return QuerySVT.model_validate({"q": out})


def compact_from_internal(query: dict) -> dict:
    """Convert stored gold/demo queries to the public compact DSL."""

    def ref(value: dict) -> str:
        return value["entity"] + (f".{value['part']}" if value.get("part") else "")

    def signal(value: dict) -> dict:
        out = {"op": value["op"], "a": ref(value["a"])}
        if "b" in value:
            out["b"] = ref(value["b"])
        for old, new in (("region", "region"), ("normalize", "normalize"),
                         ("to_box_edge", "to_box_edge"), ("unit", "unit")):
            if old in value:
                out[new] = value[old]
        return out

    def condition(value: dict) -> dict:
        op = value["op"]
        if op == "present":
            return {"op": op, "entity": ref(value["a"])}
        if op in ("lt", "gt"):
            return {"op": op, "value": value["value"], "signal": signal(value["signal"])}
        if op in ("and", "or"):
            return {"op": op, "args": [condition(item) for item in value["args"]]}
        return {"op": op, "arg": condition(value["arg"])}

    out = {"query": query["query"]}
    if "condition" in query:
        out["condition"] = condition(query["condition"])
    if "signal" in query:
        out["signal"] = signal(query["signal"])
    for old, new in (("window_s", "window"), ("min_duration_s", "min_duration"),
                     ("merge_gap_s", "merge_gap")):
        if old in query:
            out[new] = query[old]
    return out


def entities_in(obj) -> set[str]:
    """All entity ids referenced anywhere in a query (used for cropping)."""
    out: set[str] = set()
    if isinstance(obj, Ref):
        out.add(obj.entity)
    elif isinstance(obj, BaseModel):
        for v in obj.__dict__.values():
            out |= entities_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= entities_in(v)
    return out
