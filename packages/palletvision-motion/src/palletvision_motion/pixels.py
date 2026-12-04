"""Image-motion evidence for fixed-camera experimental zone logging."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

import cv2
import numpy as np

from palletvision_motion.history import MotionConfig, MotionZoneEngine, Presence
from palletvision_zones.config import Zone


class FlowField(Protocol):
    def measure(self, old_box: Sequence[float], new_box: Sequence[float]) -> dict[str, Any]: ...


class PixelMotionField:
    """Sparse optical flow with forward/backward and photometric consistency checks."""

    def __init__(
        self,
        previous: np.ndarray | None,
        current: np.ndarray,
        previous_boxes: Sequence[Sequence[float]],
        scale: float,
    ) -> None:
        self.scale = scale
        self.before: np.ndarray = np.empty((0, 2))
        self.after: np.ndarray = np.empty((0, 2))
        if previous is None or not previous_boxes:
            return
        mask = np.zeros_like(previous)
        height, width = previous.shape
        for box in previous_boxes:
            x1, y1, x2, y2 = np.asarray(box) * scale
            cv2.rectangle(
                mask,
                (max(0, int(x1)), max(0, int(y1))),
                (min(width - 1, int(x2)), min(height - 1, int(y2))),
                255,
                -1,
            )
        points = cv2.goodFeaturesToTrack(
            previous, maxCorners=2000, qualityLevel=0.005, minDistance=3, mask=mask, blockSize=3
        )
        if points is None:
            return
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        following, ok1, error = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            points,
            np.empty_like(points),
            winSize=(15, 15),
            maxLevel=3,
            criteria=criteria,
        )
        if following is None:
            return
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(
            current,
            previous,
            following,
            np.empty_like(following),
            winSize=(15, 15),
            maxLevel=3,
            criteria=criteria,
        )
        if back is None:
            return
        good = (ok1.ravel() > 0) & (ok2.ravel() > 0) & (error.ravel() < 25)
        good &= np.linalg.norm(back.reshape(-1, 2) - points.reshape(-1, 2), axis=1) < 1.0
        self.before = points.reshape(-1, 2)[good] / scale
        self.after = following.reshape(-1, 2)[good] / scale

    def measure(self, old_box: Sequence[float], new_box: Sequence[float]) -> dict[str, Any]:
        selected = np.ones(len(self.before), dtype=bool)
        for points, box in ((self.before, old_box), (self.after, new_box)):
            x1, y1, x2, y2 = box
            pad_x, pad_y = (0.05 * (x2 - x1), 0.05 * (y2 - y1))
            selected &= (points[:, 0] >= x1 + pad_x) & (points[:, 0] <= x2 - pad_x)
            selected &= (points[:, 1] >= y1 + pad_y) & (points[:, 1] <= y2 - pad_y)
        vectors = self.after[selected] - self.before[selected]
        if len(vectors) < 4:
            return dict(state="UNKNOWN", points=len(vectors), dx=0, dy=0)
        lengths = np.linalg.norm(vectors, axis=1)
        moving = lengths > 1.2
        fraction = float(moving.mean())
        if moving.sum() >= 4 and fraction >= 0.45:
            moving_vectors = vectors[moving]
            unit = (
                moving_vectors / np.maximum(1e-06, np.linalg.norm(moving_vectors, axis=1))[:, None]
            )
            coherence = float(np.linalg.norm(unit.mean(axis=0)))
            if coherence >= 0.75:
                median = np.median(moving_vectors, axis=0)
                return dict(
                    state="MOVING",
                    points=len(vectors),
                    fraction=fraction,
                    dx=float(median[0]),
                    dy=float(median[1]),
                    coherence=coherence,
                )
        if float(np.mean(lengths < 0.75)) >= 0.8:
            return dict(state="STATIONARY", points=len(vectors), fraction=fraction, dx=0, dy=0)
        return dict(state="UNKNOWN", points=len(vectors), fraction=fraction, dx=0, dy=0)


class VisualMotionEngine(MotionZoneEngine):
    def __init__(
        self,
        zones: list[Zone],
        config: MotionConfig,
        require_visual: bool = False,
        source_lock: bool = True,
    ) -> None:
        super().__init__(zones, config)
        self.require_visual = require_visual
        self.source_lock = source_lock
        self.pixel_field: FlowField | None = None
        self.pixel_evidence: dict[int, dict[str, Any]] = {}
        self.pixel_last_moving: dict[int, float] = {}
        self.frame_delta = 1 / 15
        self.pixel_counts: Counter[str] = Counter()

    def _associate(
        self, rows: list[dict[str, Any]], seconds: float
    ) -> list[tuple[Presence, dict[str, Any]]]:
        locked, used_states, used_rows = ([], set(), set())
        if self.source_lock:
            for j, row in enumerate(rows):
                for state in self.states.values():
                    if state.local_id in used_states or state.input_id != row["track_id"]:
                        continue
                    old = np.asarray(state.box)
                    new = np.asarray(row["xyxy"])
                    centre = (old[:2] + old[2:]) / 2
                    predicted = centre + np.asarray(state.velocity) * min(
                        seconds - state.last_seen, 0.5
                    )
                    scale = max(10, float(np.linalg.norm(old[2:] - old[:2])))
                    distance = float(np.linalg.norm((new[:2] + new[2:]) / 2 - predicted)) / scale
                    limit = 0.65 if state.motion == "MOVING" else self.config.association_distance
                    if distance <= limit:
                        locked.append((state, row))
                        used_states.add(state.local_id)
                        used_rows.add(j)
                        break
        retained = {k: v for k, v in self.states.items() if k in used_states}
        self.states = {k: v for k, v in self.states.items() if k not in used_states}
        matches = locked + super()._associate(
            [r for j, r in enumerate(rows) if j not in used_rows], seconds
        )
        self.states.update(retained)
        self.pixel_evidence = {
            state.local_id: self.pixel_field.measure(state.box, row["xyxy"])
            if self.pixel_field is not None
            else dict(state="UNKNOWN", points=0, dx=0, dy=0)
            for state, row in matches
        }
        return matches

    def _motion(self, state: Presence, seconds: float) -> None:
        prior = state.motion
        super()._motion(state, seconds)
        evidence = self.pixel_evidence[state.local_id]
        label = evidence["state"]
        self.pixel_counts[label] += 1
        if label == "MOVING":
            state.motion = "MOVING"
            state.last_moving = seconds
            self.pixel_last_moving[state.local_id] = seconds
            state.velocity = (evidence["dx"] / self.frame_delta, evidence["dy"] / self.frame_delta)
        elif label == "STATIONARY" or prior == "STATIONARY":
            state.motion = "STATIONARY"
            state.velocity = (0, 0)
        elif (
            self.require_visual
            and seconds - self.pixel_last_moving.get(state.local_id, -1000000000.0) > 0.2
        ):
            state.motion = "UNKNOWN"

    def update(
        self, rows: list[dict[str, Any]], seconds: float, pixel_field: FlowField | None = None
    ) -> list[dict[str, Any]]:
        if self.last_time > -1000000000.0:
            self.frame_delta = max(1e-06, seconds - self.last_time)
        self.pixel_field = pixel_field
        return super().update(rows, seconds)
