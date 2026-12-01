"""The single supported zone-event engine. Fast confirmation is the default."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from palletvision_motion.calibration import BaseEstimator, Environment
from palletvision_motion.session import PassageSession, image_environment
from palletvision_zones.config import Zone
from palletvision_zones.types import Track, Transition


class ZoneEngine:
    """Canonical zone-event engine for the demo, video inference and saved-track replay."""

    def __init__(
        self,
        zones: Sequence[Zone] | None,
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
        self.last_events: list[dict[str, Any]] = []
        self.clock = -1 / fps
        self.session = self._make(zones)

    def _make(self, zones: Sequence[Zone] | None) -> PassageSession:
        if zones is None:
            if self.environment is None:
                raise ValueError("Supply image-space zones or a calibrated camera environment")
            env = self.environment
        elif self.environment is None:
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
        self.last_events = []
        self.clock = -1 / self.fps

    def update(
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
        self.last_events = events
        return [
            Transition(e["event_type"], e["zone_id"], e["input_track_id"], e["object_type"])
            for e in events
        ]

    @classmethod
    def from_environment(
        cls,
        environment: Environment,
        estimator: BaseEstimator | None = None,
        *,
        mode: str = "fast",
        class_names: tuple[str, ...] = ("A", "B", "C"),
    ) -> ZoneEngine:
        return cls(
            None,
            (environment.width, environment.height),
            environment=environment,
            estimator=estimator,
            mode=mode,
            class_names=class_names,
        )

    @property
    def diagnostics(self) -> dict[str, int]:
        return dict(self.session.engine.diagnostics)

    @property
    def pending_count(self) -> int:
        return len(self.session.engine.pending)

    def update_rows(
        self,
        rows: list[dict[str, Any]],
        seconds: float,
        image: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Observe detector/tracker records through the same engine as typed Track callers."""
        tracks = []
        for row in rows:
            label = row["class_id"]
            if not isinstance(label, int) or not 0 <= label < len(self.class_names):
                raise ValueError("Class IDs exceed the configured class mapping")
            x1, y1, x2, y2 = (float(v) for v in row["xyxy"])
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                raise ValueError("Tracked boxes must be finite with positive area")
            tracks.append(Track(row["track_id"], self.class_names[label], (x1, y1, x2, y2)))
        self.update(tracks, seconds, image)
        return self.last_events

    def zones_of(self, track_id: int) -> list[str]:
        return self.session.zones_of(track_id)

    def reset(self) -> None:
        self.last_events = []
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
