from __future__ import annotations

from typing import Any

import pytest
from motion_helpers import geometry

from palletvision_motion.passages import PassageConfig, PassageEngine


def row(x: Any, track_id: Any = 1, label: Any = 1) -> Any:
    point = (100 + 10 * x, 100)
    return dict(
        track_id=track_id,
        class_id=label,
        xyxy=[point[0] - 10, point[1] - 20, point[0] + 10, point[1]],
    )


class Field:
    def __init__(self, state: Any = "MOVING") -> None:
        self.state = state

    def measure(self, old: Any, new: Any) -> Any:
        return dict(
            state=self.state,
            points=10,
            dx=(new[0] + new[2] - old[0] - old[2]) / 2,
            dy=(new[1] + new[3] - old[1] - old[3]) / 2,
        )


def config(**kwargs: Any) -> Any:
    return PassageConfig(confirmation_seconds=0, observations=1, class_settle_seconds=0, **kwargs)


def test_stationary_flicker_does_not_create_passages() -> None:
    engine = PassageEngine(geometry(), config())
    for i in range(30):
        assert engine.update([row(-0.1 if i % 2 else 0.1)], i / 15, Field("STATIONARY")) == []


def test_history_recovers_crossing_after_short_id_reset_and_class_flip() -> None:
    engine = PassageEngine(geometry(), config())
    events = []
    for i, x in enumerate([-1, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6]):
        events += engine.update([row(x, 1 if i < 5 else 9, 0 if i == 5 else 1)], i / 15, Field())
    assert len(events) == 1 and events[0]["event_type"] == "enter"
    assert events[0]["object_type"] == "B"
    assert engine.diagnostics["unambiguous_history_recoveries"] == 1


def test_no_recovery_ablation_loses_same_born_inside_crossing() -> None:
    engine = PassageEngine(geometry(), config(recover_history=False))
    events = []
    for i, x in enumerate([-1, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6]):
        events += engine.update([row(x, 1 if i < 5 else 9)], i / 15, Field())
    assert events == []


def test_ambiguous_same_type_neighbours_are_not_merged() -> None:
    engine = PassageEngine(geometry(), config())
    for i in range(5):
        engine.update([row(-0.1, 1), row(-0.2, 2)], i / 15, Field("STATIONARY"))
    engine.update([row(0, 3)], 5 / 15, Field())
    assert engine.diagnostics["ambiguous_handover_rejected"] > 0
    assert engine.diagnostics["unambiguous_history_recoveries"] == 0


def test_missing_observations_never_create_exit() -> None:
    engine = PassageEngine(geometry(), config())
    for i in range(10):
        assert engine.update([row(5)], i / 15, Field("STATIONARY")) == []
    assert engine.update([], 4, Field()) == []


def test_gap_does_not_apply_adjacent_frame_flow_to_stale_box() -> None:

    class Forbidden:
        def measure(self, a: Any, b: Any) -> Any:
            raise AssertionError("Stale-frame flow used")

    engine = PassageEngine(geometry(), config())
    engine.update([row(-1)], 0, Field())
    engine.update([], 1 / 15, Field())
    engine.update([row(-1)], 2 / 15, Forbidden())


def test_invalid_input_and_timestamp_are_rejected() -> None:
    engine = PassageEngine(geometry(), config())
    engine.update([], 0)
    with pytest.raises(ValueError):
        engine.update([], 0)
    with pytest.raises(ValueError):
        engine.update([row(1), row(2)], 1)


def test_fast_is_the_default_confirmation_policy() -> None:
    selected = PassageConfig()
    assert selected.observations == 1
    assert selected.confirmation_seconds == 0
    assert selected.class_settle_seconds == 0
    slower = PassageConfig.confirmed()
    assert slower.observations == 2 and slower.class_settle_seconds == 0.2


def test_selected_margin_rejects_shallow_jitter_but_keeps_deep_crossing() -> None:
    engine = PassageEngine(geometry(), config())
    events = []
    for i, x in enumerate([-1, -0.8, -0.6, -0.4, -0.2, -0.05, 0.05, 0.15, -0.05, 0.1, 0.3]):
        result = engine.update([row(x)], i / 15, Field())
        if i < 10:
            assert result == []
        events += result
    assert len(events) == 1 and events[0]["event_type"] == "enter"
    assert engine.passage.boundary_margin_pixels == 2.0


@pytest.mark.parametrize("observations", [True, 1.5, 0])
def test_observation_count_is_an_explicit_positive_integer(observations: Any) -> None:
    with pytest.raises(ValueError):
        PassageConfig(observations=observations)
