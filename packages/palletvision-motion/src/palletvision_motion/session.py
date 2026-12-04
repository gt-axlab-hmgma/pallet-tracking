"""Shared video-frame adapter for calibrated and image-coordinate fast logging."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from palletvision_motion.calibration import BaseEstimator, Environment
from palletvision_motion.fast import FastPassageEngine
from palletvision_motion.passages import PassageConfig
from palletvision_motion.pixels import PixelMotionField
from palletvision_zones.config import Zone


def image_environment(width: int, height: int, zones: Sequence[Zone]) -> Environment:
    """An explicitly uncalibrated fallback; distances remain pixels, not metres."""
    if width < 1 or height < 1:
        raise ValueError("Image dimensions must be positive")
    return Environment(
        width,
        height,
        {},
        [
            dict(
                zoneId=z.id,
                imageCorners=[],
                worldCorners=[dict(x=x, y=0, z=y) for x, y in z.polygon],
            )
            for z in zones
        ],
        metric=False,
    )


class PassageSession:
    def __init__(
        self,
        environment: Environment,
        estimator: BaseEstimator | None = None,
        *,
        mode: str = "fast",
        class_names: tuple[str, ...] = ("A", "B", "C"),
    ) -> None:
        if mode not in ("fast", "confirmed"):
            raise ValueError("Mode must be fast or confirmed")
        if estimator is not None and (not environment.metric or len(class_names) != 3):
            raise ValueError("The base estimator requires metric calibration and three classes")
        self.environment = environment
        self.estimator = estimator
        self.mode = mode
        self.class_names = class_names
        factory = PassageConfig if mode == "fast" else PassageConfig.confirmed
        self.config = factory(learned_base=estimator is not None, class_names=class_names)
        self.engine = FastPassageEngine(environment, estimator, self.config)
        self.previous: np.ndarray | None = None
        self.boxes: list[list[float]] = []

    def update(
        self, rows: list[dict[str, Any]], seconds: float, image: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        field = None
        if image is not None:
            if image.shape[:2] != (self.environment.height, self.environment.width):
                raise ValueError("Frame dimensions differ from the configured camera")
            scale = 640 / max(self.environment.width, self.environment.height)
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
