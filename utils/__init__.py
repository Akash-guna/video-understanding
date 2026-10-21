"""Utilities shared by experiments and application code."""

from __future__ import annotations

from typing import Any


def render_annotations(*args: Any, **kwargs: Any) -> Any:
    """Import the video renderer lazily, keeping CLI execution warning-free."""

    from .video_visualizer import render_annotations as _render_annotations

    return _render_annotations(*args, **kwargs)


__all__ = ["render_annotations"]
