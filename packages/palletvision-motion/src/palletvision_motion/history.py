"""Short motion histories and stationary anchors; no appearance ReID."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from palletvision_zones.boundary import boundary_distance
from palletvision_zones.config import Zone
from palletvision_zones.geometry import ground_point, point_in_polygon


@dataclass(frozen=True)
class MotionConfig:
    history_seconds: float = 0.65
    moving_distance: float = 0.12
    coherence: float = 0.65
    minimum_steps: int = 3
    moving_hold_seconds: float = 0.8
    stationary_distance: float = 0.05
    association_distance: float = 1.25
    maximum_missing_seconds: float = 1.5
    class_window_seconds: float = 1.5
    confirmation_seconds: float = 0.0
    confirmation_observations: int = 1
    margin_fraction: float = 0.01
    stable_height: bool = False

    def __post_init__(self) -> None:
        if any(not math.isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("Invalid motion configuration")
        if not 0 < self.coherence <= 1 or self.minimum_steps < 2:
            raise ValueError("Motion needs coherent observations over multiple steps")
        if self.confirmation_observations < 1 or self.association_distance <= 0:
            raise ValueError("Invalid confirmation/association setting")


@dataclass
class Cell:
    inside: bool | None = None
    candidate: bool | None = None
    since: float = 0
    observations: int = 0


@dataclass
class Presence:
    local_id: int
    input_id: int
    box: tuple[float, float, float, float]
    last_seen: float
    history: deque[tuple[float, ...]] = field(default_factory=deque)
    labels: deque[tuple[float, str]] = field(default_factory=deque)
    zones: dict[str, Cell] = field(default_factory=dict)
    velocity: tuple[float, float] = (0.0, 0.0)
    motion: str = "UNKNOWN"
    last_moving: float = -math.inf
    anchor: tuple[float, float] | None = None


class MotionZoneEngine:
    def __init__(self, zones: list[Zone], config: MotionConfig) -> None:
        self.zones, self.config = (zones, config)
        self.states: dict[int, Presence] = {}
        self.next_id = 1
        self.last_time = -math.inf
        self.diagnostics: Counter[str] = Counter()

    def label(self, state: Presence) -> str | None:
        return Counter((v for _, v in state.labels)).most_common(1)[0][0] if state.labels else None

    def _associate(
        self, rows: list[dict[str, Any]], seconds: float
    ) -> list[tuple[Presence, dict[str, Any]]]:
        states = list(self.states.values())
        matches = []
        used = set()
        if states and rows:
            a = np.array([s.box for s in states], float)
            b = np.array([r["xyxy"] for r in rows], float)
            ac, bc = ((a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2)
            dt = np.array([min(seconds - s.last_seen, 0.5) for s in states])
            velocity = np.array([s.velocity if s.motion == "MOVING" else (0, 0) for s in states])
            prediction = ac + velocity * dt[:, None]
            scales = np.maximum(10, np.linalg.norm(a[:, 2:] - a[:, :2], axis=1))
            distance = (
                np.linalg.norm(prediction[:, None, :] - bc[None, :, :], axis=2) / scales[:, None]
            )
            lo, hi = (
                np.maximum(a[:, None, :2], b[None, :, :2]),
                np.minimum(a[:, None, 2:], b[None, :, 2:]),
            )
            intersect = np.prod(np.maximum(0, hi - lo), axis=2)
            area_a, area_b = (
                np.prod(a[:, 2:] - a[:, :2], axis=1),
                np.prod(b[:, 2:] - b[:, :2], axis=1),
            )
            overlap = intersect / np.maximum(1e-06, area_a[:, None] + area_b[None, :] - intersect)
            classes = (
                np.array([self.label(s) for s in states])[:, None]
                != np.array(["ABC"[r["class_id"]] for r in rows])[None, :]
            )
            same_input = (
                np.array([s.input_id for s in states])[:, None]
                == np.array([r["track_id"] for r in rows])[None, :]
            )
            cost = distance + 0.25 * (1 - overlap) + 0.1 * classes - 0.03 * same_input
            cost[distance > self.config.association_distance] = 1000000.0
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj, strict=True):
                if cost[i, j] < 1000000.0:
                    matches.append((states[i], rows[j]))
                    used.add(j)
        for j, row in enumerate(rows):
            if j in used:
                continue
            state = Presence(self.next_id, row["track_id"], tuple(row["xyxy"]), seconds)
            self.next_id += 1
            self.states[state.local_id] = state
            matches.append((state, row))
        return matches

    def _motion(self, state: Presence, seconds: float) -> None:
        cfg = self.config
        while state.history and seconds - state.history[0][0] > cfg.history_seconds:
            state.history.popleft()
        if len(state.history) < cfg.minimum_steps + 1:
            if state.motion == "MOVING" and seconds - state.last_moving > cfg.moving_hold_seconds:
                state.motion = "UNKNOWN"
            return
        history = np.array(state.history, float)
        centres = (history[:, 1:3] + history[:, 3:5]) / 2
        times = history[:, 0]
        size = max(10, float(np.median(np.linalg.norm(history[:, 3:5] - history[:, 1:3], axis=1))))
        steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
        net = float(np.linalg.norm(centres[-1] - centres[0]))
        coherence = net / max(1e-06, float(steps.sum()))
        active = int(np.count_nonzero(steps > 0.01 * size))
        span = times[-1] - times[0]
        if span < 0.13:
            return
        if (
            net / size >= cfg.moving_distance
            and coherence >= cfg.coherence
            and (active >= cfg.minimum_steps)
        ):
            state.motion = "MOVING"
            state.last_moving = seconds
            tc = times - times.mean()
            velocity = (tc[:, None] * (centres - centres.mean(axis=0))).sum(axis=0) / max(
                1e-06, float((tc * tc).sum())
            )
            state.velocity = tuple(velocity)
        elif seconds - state.last_moving <= cfg.moving_hold_seconds:
            state.motion = "MOVING"
        elif net / size <= cfg.stationary_distance:
            if state.motion != "STATIONARY":
                self.diagnostics["stationary_locks"] += 1
            state.motion = "STATIONARY"
            state.velocity = (0.0, 0.0)
        else:
            state.motion = "UNKNOWN"

    def update(self, rows: list[dict[str, Any]], seconds: float) -> list[dict[str, Any]]:
        if not math.isfinite(seconds) or seconds <= self.last_time:
            raise ValueError("Timestamps must increase")
        for row in rows:
            a, b, c, d = row["xyxy"]
            if not all(math.isfinite(v) for v in (a, b, c, d)) or c <= a or d <= b:
                raise ValueError("Invalid box")
        self.last_time = seconds
        for key in list(self.states):
            if seconds - self.states[key].last_seen > self.config.maximum_missing_seconds:
                del self.states[key]
                self.diagnostics["expired_missing"] += 1
        events = []
        for state, row in self._associate(rows, seconds):
            if state.input_id != row["track_id"]:
                self.diagnostics["local_input_id_changes"] += 1
            state.input_id = row["track_id"]
            state.box, state.last_seen = (tuple(row["xyxy"]), seconds)
            state.history.append((seconds, *state.box))
            state.labels.append((seconds, "ABC"[row["class_id"]]))
            while state.labels and seconds - state.labels[0][0] > self.config.class_window_seconds:
                state.labels.popleft()
            self._motion(state, seconds)
            point = ground_point(state.box)
            if self.config.stable_height and state.motion == "MOVING" and (len(state.history) >= 3):
                height = float(np.median([v[4] - v[2] for v in state.history]))
                point = (point[0], (state.box[1] + state.box[3]) / 2 + height / 2)
            if state.anchor is None or state.motion != "STATIONARY":
                state.anchor = point
            else:
                point = state.anchor
            margin = min(
                2.0,
                self.config.margin_fraction
                * min(state.box[2] - state.box[0], state.box[3] - state.box[1]),
            )
            for zone in self.zones:
                cell = state.zones.setdefault(zone.id, Cell())
                if boundary_distance(point, zone.polygon) <= margin:
                    cell.candidate, cell.observations = (None, 0)
                    continue
                inside = point_in_polygon(point, zone.polygon)
                if cell.inside is None:
                    cell.inside = inside
                    continue
                if inside == cell.inside:
                    cell.candidate, cell.observations = (None, 0)
                    continue
                if state.motion != "MOVING":
                    self.diagnostics["unconfirmed_motion_boundary_frames"] += 1
                    cell.candidate, cell.observations = (None, 0)
                    continue
                if cell.candidate != inside:
                    cell.candidate, cell.since, cell.observations = (inside, seconds, 0)
                cell.observations += 1
                if (
                    cell.observations < self.config.confirmation_observations
                    or seconds - cell.since + 1e-09 < self.config.confirmation_seconds
                ):
                    continue
                events.append(
                    dict(
                        event_type="enter" if inside else "exit",
                        zone_id=zone.id,
                        object_type=self.label(state),
                        time_seconds=seconds,
                        local_track_id=state.local_id,
                        input_track_id=state.input_id,
                        motion=state.motion,
                        anchor=list(point),
                    )
                )
                cell.inside = inside
                cell.candidate, cell.observations = (None, 0)
        return events
