"""Shared video-frame adapter for image-coordinate fast logging."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from palletvision_motion.fast import FastPassageEngine
from palletvision_motion.geometry import ImageGeometry
from palletvision_motion.passages import PassageConfig
from palletvision_motion.pixels import PixelMotionField


class PassageSession:
    def __init__(
        self,
        geometry: ImageGeometry,
        *,
        mode: str = "fast",
        class_names: tuple[str, ...] = ("A", "B", "C"),
    ) -> None:
        if mode not in ("fast", "confirmed"):
            raise ValueError("Mode must be fast or confirmed")
        self.geometry = geometry
        self.mode = mode
        self.class_names = class_names
        factory = PassageConfig if mode == "fast" else PassageConfig.confirmed
        self.config = factory(class_names=class_names)
        self.engine = FastPassageEngine(geometry, self.config)
        self.previous: np.ndarray | None = None
        self.boxes: list[list[float]] = []

    def update(
        self, rows: list[dict[str, Any]], seconds: float, image: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        field = None
        if image is not None:
            if image.shape[:2] != (self.geometry.height, self.geometry.width):
                raise ValueError("Frame dimensions differ from the configured camera")
            scale = 640 / max(self.geometry.width, self.geometry.height)
            gray = cv2.cvtColor(
                cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            field = PixelMotionField(self.previous, gray, self.boxes, scale)
            self.previous = gray
        else:
            self.previous = None
        result = self.engine.update(rows, seconds, field)
        self.boxes = [list(row["xyxy"]) for row in rows]
        return result

    def zones_of(self, input_track_id: int) -> list[str]:
        for state in self.engine.states.values():
            if state.input_id == input_track_id:
                return [
                    name
                    for name, member in self.engine.gates.get(state.local_id, {}).items()
                    if member.inside
                ]
        return []
