import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp_s: float
    image: np.ndarray  # BGR, HxWx3 uint8


def parse_source(value: str) -> int | str:
    """A bare integer means a camera index (laptop webcam is 0); anything else is a path."""
    return int(value) if value.isdigit() else value


class FrameSource:
    """Yields frames from a video file or webcam, optionally thinned to a fixed rate."""

    def __init__(self, source: int | str | Path, fps: float | None = None) -> None:
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("Processing rate must be finite and positive")
        self._cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not self._cap.isOpened():
            raise OSError(f"cannot open video source: {source}")
        reported = self._cap.get(cv2.CAP_PROP_FPS)
        self.source_fps = reported if math.isfinite(reported) and reported > 0 else 0.0
        self.effective_fps = (
            min(fps, self.source_fps) if fps and self.source_fps else self.source_fps
        )
        self._interval = self.source_fps / self.effective_fps if self.effective_fps else 1.0

    def __iter__(self) -> Iterator[Frame]:
        index = 0
        next_sample = 0.0
        began = time.monotonic()
        while True:
            ok, image = self._cap.read()
            if not ok:
                return
            if index + 1e-9 >= next_sample:
                timestamp = index / self.source_fps if self.source_fps else time.monotonic() - began
                yield Frame(index, timestamp, image)
                next_sample += self._interval
            index += 1

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
