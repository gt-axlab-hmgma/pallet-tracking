"""The single supported zone-event engine. Fast confirmation is the default."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from palletvision_motion.geometry import ImageGeometry
from palletvision_motion.session import PassageSession
from palletvision_zones.config import Zone
from palletvision_zones.types import Track, Transition


class ZoneEngine:
    """Canonical image-zone engine for demo, inference and saved-track replay."""

    def __init__(
        self,
        zones: Sequence[Zone],
        image_size: tuple[int, int],
        *,
        fps: float = 15,
        mode: str = "fast",
        class_names: tuple[str, ...] = ("pallet_unknown",),
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Processing rate must be finite and positive")
        self.fps, self.mode, self.class_names = fps, mode, class_names
        self.image_size = image_size
        self.last_events: list[dict[str, Any]] = []
        self.clock = -1 / fps
        self.session = self._make(zones)

    def _make(self, zones: Sequence[Zone]) -> PassageSession:
        return PassageSession(
            ImageGeometry(*self.image_size, zones), mode=self.mode, class_names=self.class_names
        )

    def set_zones(self, zones: Sequence[Zone]) -> None:
        self.session = self._make(zones)
        self.last_events = []
        self.clock = -1 / self.fps

    def update(
        self, tracks: Sequence[Track], seconds: float | None = None, image: np.ndarray | None = None
    ) -> list[Transition]:
        if image is not None:
            height, width = image.shape[:2]
            if (width, height) != self.image_size:
                if self.session.geometry.zones:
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
    def from_geometry(
        cls,
        geometry: ImageGeometry,
        *,
        mode: str = "fast",
        class_names: tuple[str, ...] = ("A", "B", "C"),
    ) -> ZoneEngine:
        return cls(
            geometry.zones,
            (geometry.width, geometry.height),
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
        self.set_zones(self.session.geometry.zones)
