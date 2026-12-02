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


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps

    def to_json(self) -> dict:
        return {
            "fps": round(self.fps, 3),
            "frame_size": [self.width, self.height],
            "frame_count": self.n_frames,
            "duration_s": round(self.duration_s, 3),
        }


class FrameSource(Protocol):
    def info(self) -> VideoInfo: ...
    def get(self, frame: int): ...  # -> PIL.Image.Image


class SyntheticFrames:
    def __init__(self, svt: SVT):
        from .demo_scene import render_frame
        self.svt, self._render = svt, render_frame

    def info(self) -> VideoInfo:
        return VideoInfo(self.svt.fps, self.svt.width, self.svt.height, self.svt.n_frames)

    def get(self, frame: int):
        if not 0 <= frame < self.svt.n_frames:
            raise IndexError(f"frame {frame} outside 0..{self.svt.n_frames - 1}")
        return self._render(self.svt, frame)


class VideoFrames:
    """Random access into a video file. Uses OpenCV if installed, else PyAV."""

    def __init__(self, path: str):
        self.path = path
        try:
            import cv2  # noqa: F401
            self._backend = "cv2"
        except ImportError:
            try:
                import av  # noqa: F401
                self._backend = "av"
            except ImportError as e:
                raise ImportError(
                    "real video inspection requires OpenCV or PyAV; install `av>=14`"
                ) from e
        self._info = self._probe()

    def _probe(self) -> VideoInfo:
        if self._backend == "cv2":
            import cv2
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                raise ValueError(f"cannot open video '{self.path}'")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            n_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            cap.release()
        else:
            import av
            with av.open(self.path) as container:
                stream = container.streams.video[0]
                fps = float(stream.average_rate or stream.base_rate or 0)
                width, height = int(stream.width), int(stream.height)
                n_frames = int(stream.frames or 0)
                if not n_frames and stream.duration is not None and stream.time_base is not None:
                    n_frames = int(round(float(stream.duration * stream.time_base) * fps))
        if fps <= 0 or width <= 0 or height <= 0 or n_frames <= 0:
            raise ValueError(
                f"invalid video metadata for '{self.path}': "
                f"fps={fps}, size={width}x{height}, frames={n_frames}"
            )
        return VideoInfo(fps, width, height, n_frames)

    def info(self) -> VideoInfo:
        return self._info

    def get(self, frame: int):
        from PIL import Image
        if not 0 <= frame < self._info.n_frames:
            raise IndexError(f"frame {frame} outside 0..{self._info.n_frames - 1}")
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


def frames_at_times(frames: FrameSource, timestamps_s: list[float]) -> list["Crop"]:
    """Read full frames at timestamps, preserving the requested temporal order."""
    info = frames.info()
    out = []
    for t in timestamps_s:
        if not 0 <= t < info.duration_s:
            raise ValueError(
                f"timestamp {t} outside video duration 0..{info.duration_s:.3f} seconds"
            )
        frame = min(int(round(t * info.fps)), info.n_frames - 1)
        out.append(Crop(frame, round(frame / info.fps, 3), frames.get(frame)))
    return out


@dataclass
class Crop:
    frame: int
    time_s: float
    image: object  # PIL.Image.Image
    source_box: tuple[int, int, int, int] | None = None
    cropped: bool = False

    def data_uri(self, quality: int = 85) -> str:
        buf = io.BytesIO()
        self.image.save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def crop_clip(svt: SVT, frames: FrameSource, interval: tuple[int, int],
              entities: set[str], k: int = 4, max_side: int = 448,
              pad: float = 0.25, min_side_px: int = 96) -> list[Crop]:
    a, b = interval
    picks = np.unique(np.linspace(a, b, num=min(k, b - a + 1)).round().astype(int))
    # Union all referenced boxes over the interval. In class mode this includes
    # every frame-local instance and deliberately makes no identity assumption.
    boxes = []
    for entity in entities:
        try:
            boxes.append(svt.boxes_for(entity)[a:b + 1].reshape(-1, 4))
        except KeyError:
            continue
    if boxes:
        allb = np.concatenate(boxes)
        allb = allb[~np.isnan(allb[:, 0])]
    else:
        allb = np.empty((0, 4))
    cropped = bool(len(allb))
    if cropped:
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
        pixel_box = tuple(int(round(v)) for v in box)
        img = frames.get(int(fr)).crop(pixel_box)
        scale = max_side / max(img.size)
        if scale < 1:
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
        out.append(Crop(int(fr), round(fr / svt.fps, 2), img,
                        source_box=pixel_box, cropped=cropped))
    return out
