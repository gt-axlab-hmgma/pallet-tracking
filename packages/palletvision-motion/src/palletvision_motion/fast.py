"""Coherent box-motion fallback when a small pallet has too few image features."""

from __future__ import annotations

import numpy as np

from palletvision_motion.calibration import BaseEstimator, Environment
from palletvision_motion.history import Presence
from palletvision_motion.passages import PassageConfig, PassageEngine


class FastPassageEngine(PassageEngine):
    """Default passage engine, including fallback for weak image-motion evidence."""

    def __init__(
        self,
        environment: Environment,
        estimator: BaseEstimator | None,
        config: PassageConfig | None = None,
    ) -> None:
        super().__init__(environment, estimator, config or PassageConfig())

    def _motion(self, state: Presence, seconds: float) -> None:
        super()._motion(state, seconds)
        evidence = self.pixel_evidence[state.local_id]
        if evidence["state"] == "MOVING" or len(state.history) < 6:
            return
        if evidence["state"] == "STATIONARY" and evidence["points"] >= 6:
            return
        history = np.asarray(state.history)
        times, boxes = (history[:, 0], history[:, 1:])
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        size = boxes[:, 2:] - boxes[:, :2]
        span = times[-1] - times[0]
        if span < 0.35:
            return
        steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
        delta = centres[-1] - centres[0]
        net = np.linalg.norm(delta)
        scale = max(10, float(np.median(np.linalg.norm(size, axis=1))))
        coherence = net / max(1e-06, float(steps.sum()))
        shape_ratio = (size.max(axis=0) / np.maximum(1, size.min(axis=0))).max()
        if net / scale < 0.18 or coherence < 0.85 or shape_ratio > 1.3:
            return
        floor = self.environment.floor(centres[[0, -1]])
        speed = float(np.linalg.norm(floor[1] - floor[0]) / span)
        if not self.environment.metric:
            speed = net / (scale * span)
        if not 0.15 <= speed <= 12:
            return
        velocity = delta / span
        state.motion, state.velocity, state.last_moving = ("MOVING", tuple(velocity), seconds)
        # The vote is box evidence, not a measured optical-flow vector.
        self.pixel_evidence[state.local_id] = dict(
            state="MOVING",
            points=evidence["points"],
            dx=float(velocity[0] * self.frame_delta),
            dy=float(velocity[1] * self.frame_delta),
            source="coherent_box_fallback",
        )
        self.diagnostics["coherent_box_fallback_frames"] += 1
