"""Calibrated passages, preserving boundary evidence over short track resets."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from palletvision_motion.calibration import BaseEstimator, Environment
from palletvision_motion.history import MotionConfig, Presence
from palletvision_motion.pixels import FlowField, VisualMotionEngine
from palletvision_zones.boundary import boundary_distance
from palletvision_zones.geometry import point_in_polygon


@dataclass(frozen=True)
class PassageConfig:
    learned_base: bool = True
    recover_history: bool = True
    confirmation_seconds: float = 0.0
    observations: int = 1
    class_settle_seconds: float = 0.0
    boundary_margin_metres: float = 0.1
    handover_seconds: float = 0.8
    handover_distance: float = 0.65
    class_names: tuple[str, ...] = ("A", "B", "C")

    @classmethod
    def confirmed(cls, **options: Any) -> PassageConfig:
        """Add a second boundary observation and a short class-settling delay."""
        return cls(confirmation_seconds=1 / 15, observations=2, class_settle_seconds=0.2, **options)

    def __post_init__(self) -> None:
        numeric = [
            self.confirmation_seconds,
            self.class_settle_seconds,
            self.boundary_margin_metres,
            self.handover_seconds,
            self.handover_distance,
        ]
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("Passage classes must be nonempty and unique")
        if any(not math.isfinite(x) or x < 0 for x in numeric) or self.observations < 1:
            raise ValueError("Invalid passage settings")


@dataclass
class Gate:
    inside: bool | None = None
    depth: float = 0
    candidate: bool | None = None
    since: float = 0
    observations: int = 0


class PassageEngine(VisualMotionEngine):
    def __init__(
        self, environment: Environment, estimator: BaseEstimator | None, config: PassageConfig
    ) -> None:
        super().__init__([], MotionConfig(class_window_seconds=0.5), require_visual=True)
        self.environment, self.estimator, self.passage = (environment, estimator, config)
        self.floor_zones = [
            (z["zoneId"], tuple((p["x"], p["z"]) for p in z["worldCorners"]))
            for z in environment.zones
        ]
        self.gates: dict[int, dict[str, Gate]] = {}
        self.points: dict[int, np.ndarray] = {}
        self.pending: list[dict[str, Any]] = []
        self.motion_votes: dict[int, deque[tuple[float, bool]]] = {}
        self.diagnostics = Counter()

    def _associate(
        self, rows: list[dict[str, Any]], seconds: float
    ) -> list[tuple[Presence, dict[str, Any]]]:
        active = {r["track_id"] for r in rows}
        matches, used_states, used_rows = ([], set(), set())

        def distance(state: Presence, row: Any) -> Any:
            old, new = (np.asarray(state.box), np.asarray(row["xyxy"]))
            dt = min(seconds - state.last_seen, self.passage.handover_seconds)
            velocity = np.asarray(state.velocity) if state.motion == "MOVING" else np.zeros(2)
            predicted = (old[:2] + old[2:]) / 2 + velocity * dt
            return float(
                np.linalg.norm((new[:2] + new[2:]) / 2 - predicted)
                / max(10.0, float(np.linalg.norm(old[2:] - old[:2])))
            )

        for j, row in enumerate(rows):
            candidates = [
                s
                for s in self.states.values()
                if s.input_id == row["track_id"] and distance(s, row) <= 1.0
            ]
            if len(candidates) == 1:
                state = candidates[0]
                matches.append((state, row))
                used_states.add(state.local_id)
                used_rows.add(j)
        if self.passage.recover_history:
            proposals = {}
            for j, row in enumerate(rows):
                if j in used_rows:
                    continue
                proposals[j] = [
                    s
                    for s in self.states.values()
                    if s.local_id not in used_states
                    and s.input_id not in active
                    and (seconds - s.last_seen <= self.passage.handover_seconds)
                    and (distance(s, row) <= self.passage.handover_distance)
                ]
            claims = Counter(s.local_id for states in proposals.values() for s in states)
            for j, states in proposals.items():
                # Both sides must agree uniquely; never combine active neighbours.
                if len(states) == 1 and claims[states[0].local_id] == 1:
                    state = states[0]
                    matches.append((state, rows[j]))
                    used_states.add(state.local_id)
                    used_rows.add(j)
                    self.diagnostics["unambiguous_history_recoveries"] += 1
                elif states:
                    self.diagnostics["ambiguous_handover_rejected"] += 1
        for j, row in enumerate(rows):
            if j not in used_rows:
                for key in [k for k, s in self.states.items() if s.input_id == row["track_id"]]:
                    del self.states[key]
                    for mapping in (
                        self.gates,
                        self.points,
                        self.motion_votes,
                        self.pixel_last_moving,
                    ):
                        mapping.pop(key, None)
                    self.diagnostics["same_id_jump_reinitialized"] += 1
                state = Presence(self.next_id, row["track_id"], tuple(row["xyxy"]), seconds)
                self.next_id += 1
                self.states[state.local_id] = state
                matches.append((state, row))
        # Flow spans adjacent images, so new and stale tracks supply UNKNOWN evidence.
        self.pixel_evidence = {
            s.local_id: self.pixel_field.measure(s.box, r["xyxy"])
            if self.pixel_field is not None
            and s.history
            and (abs(seconds - s.last_seen - self.frame_delta) < 1e-05)
            else dict(state="UNKNOWN", points=0, dx=0, dy=0)
            for s, r in matches
        }
        return matches

    def update(
        self, rows: list[dict[str, Any]], seconds: float, pixel_field: FlowField | None = None
    ) -> list[dict[str, Any]]:
        if not math.isfinite(seconds) or seconds <= self.last_time:
            raise ValueError("Timestamps must increase")
        if len({r["track_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate input track")
        for row in rows:
            a, b, c, d = row["xyxy"]
            if not all(math.isfinite(v) for v in (a, b, c, d)) or c <= a or d <= b:
                raise ValueError("Invalid box")
            if not isinstance(row["class_id"], int) or not 0 <= row["class_id"] < len(
                self.passage.class_names
            ):
                raise ValueError("Invalid class")
        self.frame_delta = seconds - self.last_time if math.isfinite(self.last_time) else 1 / 15
        self.last_time, self.pixel_field = (seconds, pixel_field)
        for key in list(self.states):
            if seconds - self.states[key].last_seen > 1.5:
                del self.states[key]
                for mapping in (self.gates, self.points, self.motion_votes, self.pixel_last_moving):
                    mapping.pop(key, None)
                self.diagnostics["expired_without_event"] += 1
        events = []
        matches = self._associate(rows, seconds)
        if matches:
            boxes = np.array([r["xyxy"] for _, r in matches])
            labels = [r["class_id"] for _, r in matches]
            if self.passage.learned_base:
                if self.estimator is None:
                    raise ValueError("Learned base positioning requires a fitted estimator")
                measured = self.estimator.points(self.environment, boxes, labels)
            else:
                measured = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
        for (state, row), point in zip(matches, measured if matches else [], strict=True):
            previous_time = state.last_seen
            state.input_id, state.box, state.last_seen = (
                row["track_id"],
                tuple(row["xyxy"]),
                seconds,
            )
            state.history.append((seconds, *state.box))
            state.labels.append((seconds, self.passage.class_names[row["class_id"]]))
            while state.labels and seconds - state.labels[0][0] > 0.5:
                state.labels.popleft()
            self._motion(state, seconds)
            evidence = self.pixel_evidence[state.local_id]
            votes = self.motion_votes.setdefault(state.local_id, deque())
            votes.append((seconds, evidence["state"] == "MOVING"))
            while votes and seconds - votes[0][0] > 0.25:
                votes.popleft()
            moving = sum((v for _, v in votes)) >= 2 and state.motion == "MOVING"
            if state.local_id in self.points:
                old = self.points[state.local_id]
                if state.motion == "STATIONARY":
                    point = old
                elif evidence["state"] == "MOVING" and seconds - previous_time <= 0.1:
                    prediction = old + np.array([evidence["dx"], evidence["dy"]])
                    size = np.linalg.norm(np.asarray(state.box[2:]) - state.box[:2])
                    if np.linalg.norm(prediction - point) < 0.45 * size:
                        point = 0.7 * prediction + 0.3 * point
                    else:
                        # Keep the motion prior when a detection rectangle jumps.
                        point = prediction
                        self.diagnostics["box_jump_rejected"] += 1
            self.points[state.local_id] = point
            floor = tuple(self.environment.floor([point])[0])
            cells = self.gates.setdefault(state.local_id, {})
            for name, polygon in self.floor_zones:
                member = cells.setdefault(name, Gate())
                inside = point_in_polygon(floor, polygon)
                depth = boundary_distance(floor, polygon)
                # First sighting establishes occupancy, never an entry event.
                if member.inside is None:
                    member.inside, member.depth = (inside, depth)
                    continue
                if inside == member.inside:
                    member.depth = max(member.depth, depth)
                    member.candidate, member.observations = (None, 0)
                    continue
                margin = self.passage.boundary_margin_metres if self.environment.metric else 2.0
                if depth <= margin or not moving:
                    member.candidate, member.observations = (None, 0)
                    continue
                if member.candidate != inside:
                    member.candidate, member.since, member.observations = (inside, seconds, 0)
                member.observations += 1
                if (
                    member.observations < self.passage.observations
                    or seconds - member.since + 1e-06 < self.passage.confirmation_seconds
                ):
                    continue
                self.pending.append(
                    dict(
                        event_type="enter" if inside else "exit",
                        zone_id=name,
                        local_track_id=state.local_id,
                        crossing_time_seconds=member.since,
                        ready_at=seconds + self.passage.class_settle_seconds,
                        anchor=point.tolist(),
                        floor_point=list(floor),
                    )
                )
                member.inside, member.depth = (inside, depth)
                member.candidate, member.observations = (None, 0)
        remaining = []
        for event in self.pending:
            pending_state = self.states.get(event["local_track_id"])
            if pending_state is None or seconds - event["crossing_time_seconds"] > 1.2:
                self.diagnostics["unresolved_type_or_expired_passage"] += 1
                continue
            counts = Counter((label for _, label in pending_state.labels))
            label, count = counts.most_common(1)[0]
            if (
                seconds >= event["ready_at"]
                and len(pending_state.labels) >= 3
                and (count / len(pending_state.labels) >= 0.65)
            ):
                events.append(
                    dict(
                        event,
                        object_type=label,
                        time_seconds=seconds,
                        input_track_id=pending_state.input_id,
                        motion="MOVING",
                    )
                )
            else:
                remaining.append(event)
        self.pending = remaining
        return events
