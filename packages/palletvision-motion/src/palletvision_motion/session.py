"""Shared video-frame adapter for calibrated and image-coordinate fast logging."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from palletvision_motion.calibration import BaseEstimator, Environment
from palletvision_motion.fast import FastPassageEngine
from palletvision_motion.passages import PassageConfig
from palletvision_motion.pixels import PixelMotionField
from palletvision_zones.config import Zone
from palletvision_zones.engine import Track, Transition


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


class FastZoneAdapter:
    """The demo's zone-engine interface, using the same passage session as inference."""

    def __init__(
        self,
        zones: Sequence[Zone],
        image_size: tuple[int, int],
        *,
        fps: float = 15,
        mode: str = "fast",
        class_names: tuple[str, ...] = ("pallet_unknown",),
        environment: Environment | None = None,
        estimator: BaseEstimator | None = None,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Processing rate must be finite and positive")
        self.fps, self.mode, self.class_names = fps, mode, class_names
        self.image_size = image_size
        self.environment, self.estimator = environment, estimator
        self.clock = -1 / fps
        self.session = self._make(zones)

    def _make(self, zones: Sequence[Zone]) -> PassageSession:
        if self.environment is None:
            env = image_environment(*self.image_size, zones)
        else:
            env = Environment(
                self.environment.width,
                self.environment.height,
                self.environment.camera,
                [],
                metric=self.environment.metric,
            )
            for zone in zones:
                corners = env.floor(zone.polygon)
                env.zones.append(
                    dict(
                        zoneId=zone.id,
                        imageCorners=[],
                        worldCorners=[dict(x=float(x), y=0, z=float(y)) for x, y in corners],
                    )
                )
        return PassageSession(env, self.estimator, mode=self.mode, class_names=self.class_names)

    def set_zones(self, zones: Sequence[Zone]) -> None:
        self.session = self._make(zones)
        self.clock = -1 / self.fps

    def observe(
        self, tracks: Sequence[Track], seconds: float | None = None, image: np.ndarray | None = None
    ) -> list[Transition]:
        if image is not None and self.environment is None:
            height, width = image.shape[:2]
            if (width, height) != self.image_size:
                if self.session.environment.zones:
                    raise ValueError("Frame changed size; redraw the zones for the new camera")
                self.image_size = (width, height)
                self.session = self._make([])
        now = self.clock + 1 / self.fps if seconds is None else seconds
        self.clock = now
        rows = [
            dict(
                track_id=t.track_id,
                class_id=self.class_names.index(t.object_type),
                xyxy=list(t.box),
            )
            for t in tracks
        ]
        events = self.session.update(rows, now, image)
        return [
            Transition(e["event_type"], e["zone_id"], e["input_track_id"], e["object_type"])
            for e in events
        ]

    def update(self, tracks: Sequence[Track]) -> list[Transition]:
        return self.observe(tracks)

    def zones_of(self, track_id: int) -> list[str]:
        return self.session.zones_of(track_id)

    def remove_track(self, track_id: int) -> list[Transition]:
        # Tracker retirement does not establish a physical boundary crossing.
        return []

    def reset(self) -> None:
        zones = [
            Zone(z["zoneId"], tuple((p["x"], p["z"]) for p in z["worldCorners"]))
            for z in self.session.environment.zones
        ]
        if self.environment is None:
            self.set_zones(zones)
        else:
            self.session = PassageSession(
                self.session.environment,
                self.estimator,
                mode=self.mode,
                class_names=self.class_names,
            )
            self.clock = -1 / self.fps
