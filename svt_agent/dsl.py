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
