"""Frame access and cropping for the verifier.

The verifier never sees full frames: for each candidate interval we sample k
frames, crop to the union box of the entities the query referenced (plus
padding), and downscale to a fixed size so image-token cost per call is known.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .svt import SVT


class FrameSource(Protocol):
    def get(self, frame: int): ...  # -> PIL.Image.Image


class SyntheticFrames:
    def __init__(self, svt: SVT):
        from .demo_scene import render_frame
        self.svt, self._render = svt, render_frame

    def get(self, frame: int):
        return self._render(self.svt, frame)


class VideoFrames:
    """Random access into a video file. Uses OpenCV if installed, else PyAV."""

    def __init__(self, path: str):
        self.path = path
        try:
            import cv2  # noqa: F401
            self._backend = "cv2"
        except ImportError:
            import av  # noqa: F401
            self._backend = "av"

    def get(self, frame: int):
        from PIL import Image
        if self._backend == "cv2":
            import cv2
            cap = cv2.VideoCapture(self.path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
            cap.release()
            if not ok:
                raise IndexError(f"cannot read frame {frame} of {self.path}")
            return Image.fromarray(bgr[:, :, ::-1])
        import av
        with av.open(self.path) as c:
            for i, f in enumerate(c.decode(video=0)):
                if i == frame:
                    return f.to_image()
        raise IndexError(f"cannot read frame {frame} of {self.path}")


def frame_source_for(svt: SVT) -> FrameSource:
    return VideoFrames(svt.video) if svt.video else SyntheticFrames(svt)


@dataclass
class Crop:
    frame: int
    time_s: float
    image: object  # PIL.Image.Image

    def data_uri(self, quality: int = 85) -> str:
        buf = io.BytesIO()
        self.image.save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def crop_clip(svt: SVT, frames: FrameSource, interval: tuple[int, int],
              entities: set[str], k: int = 4, max_side: int = 448,
              pad: float = 0.25, min_side_px: int = 96) -> list[Crop]:
    a, b = interval
    picks = np.unique(np.linspace(a, b, num=min(k, b - a + 1)).round().astype(int))
    # union box of referenced entities over the interval
    boxes = [svt.tracks[e].boxes[a:b + 1] for e in entities if e in svt.tracks]
    if boxes:
        allb = np.concatenate(boxes)
        allb = allb[~np.isnan(allb[:, 0])]
    else:
        allb = np.empty((0, 4))
    if len(allb):
        x1, y1 = allb[:, 0].min(), allb[:, 1].min()
        x2, y2 = allb[:, 2].max(), allb[:, 3].max()
        w, h = max(x2 - x1, min_side_px), max(y2 - y1, min_side_px)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
        box = (max(0, cx - w / 2), max(0, cy - h / 2),
               min(svt.width, cx + w / 2), min(svt.height, cy + h / 2))
    else:
        box = (0, 0, svt.width, svt.height)
    out = []
    for fr in picks:
        img = frames.get(int(fr)).crop(tuple(int(round(v)) for v in box))
        scale = max_side / max(img.size)
        if scale < 1:
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
        out.append(Crop(int(fr), round(fr / svt.fps, 2), img))
    return out
