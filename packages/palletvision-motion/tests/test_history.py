from __future__ import annotations

from typing import Any

import pytest

from palletvision_motion.history import MotionConfig, MotionZoneEngine
from palletvision_zones.config import Zone

ZONE = Zone("z", ((0, 0), (100, 0), (100, 100), (0, 100)))


def row(x: Any, tid: Any = 1, label: Any = 0, y: Any = 50) -> Any:
    return dict(track_id=tid, class_id=label, xyxy=[x - 5, y - 10, x + 5, y])


def test_stationary_height_flicker_does_not_create_movement_events() -> None:
    engine = MotionZoneEngine([ZONE], MotionConfig())
    for i in range(45):
        height = 30 if i % 2 else 70
        box = dict(track_id=i + 1, class_id=0, xyxy=[40, 80 - height / 2, 60, 80 + height / 2])
        assert engine.update([box], i / 15) == []


def test_visible_crossing_at_final_frame_is_not_lost_to_future_confirmation() -> None:
    engine = MotionZoneEngine([ZONE], MotionConfig(margin_fraction=0))
    events = []
    for i, x in enumerate([-30, -25, -20, -15, -10, -5, -1, 5]):
        events += engine.update([row(x, tid=i + 1)], i / 15)
    assert len(events) == 1 and events[0]["event_type"] == "enter"
    assert events[0]["time_seconds"] == 7 / 15


def test_moving_pallet_flicker_is_not_classified_static_by_default() -> None:
    engine = MotionZoneEngine([ZONE], MotionConfig(margin_fraction=0))
    events = []
    for i, x in enumerate([-30, -25, -20, -15, -10, -5, 0, 5, 10, 15]):
        observations = [] if i == 5 else [row(x, tid=i + 1)]
        events += engine.update(observations, i / 15)
    assert sum(e["event_type"] == "enter" for e in events) == 1


def test_missing_pallet_never_causes_exit() -> None:
    engine = MotionZoneEngine([ZONE], MotionConfig())
    for i in range(20):
        assert engine.update([row(50)], i / 15) == []
    assert engine.update([], 5) == []
    for i in range(20):
        assert engine.update([row(50, tid=99)], 6 + i / 15) == []


def test_two_simultaneous_opposite_movements_do_not_cancel() -> None:
    engine = MotionZoneEngine([ZONE], MotionConfig(margin_fraction=0))
    events = []
    for i in range(10):
        events += engine.update(
            [row(-30 + 5 * i, tid=i * 2 + 1, y=30), row(70 + 5 * i, tid=i * 2 + 2, y=70)], i / 15
        )
    assert sorted(e["event_type"] for e in events) == ["enter", "exit"]


def test_timestamp_and_configuration_validation() -> None:
    engine = MotionZoneEngine([ZONE], MotionConfig())
    engine.update([], 0)
    with pytest.raises(ValueError):
        engine.update([], 0)
    with pytest.raises(ValueError):
        MotionConfig(coherence=0)
