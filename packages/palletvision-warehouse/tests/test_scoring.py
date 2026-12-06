from typing import Any

import pytest

from palletvision_warehouse.scoring import match_events


def event(seconds: float, **extra: Any) -> dict[str, Any]:
    return dict(event_type="enter", object_type="B", zone_id="z", time_seconds=seconds, **extra)


def test_ids_do_not_affect_scoring_and_duplicates_count_as_false() -> None:
    result = match_events([event(10, gt_instance_id=9)], [event(10.1, track_id=99), event(10.2)])
    assert result["scores"]["enter"]["tp"] == 1
    assert result["scores"]["enter"]["fp"] == 1


def test_startup_is_symmetric_and_original_indices_are_retained() -> None:
    result = match_events([event(0.5), event(5)], [event(0.8), event(5.2)])
    assert result["pairs"] == [(1, 1)]
    assert result["excluded_startup"] == {"truth": 1, "predicted": 1}


def test_clip_end_misses_are_not_removed() -> None:
    assert match_events([event(119.93)], [])["scores"]["enter"]["fn"] == 1


def test_assignment_maximizes_capture_before_timing_closeness() -> None:
    result = match_events([event(10), event(12)], [event(8.1), event(10.1)])
    assert result["scores"]["enter"]["tp"] == 2


def test_invalid_predictions_are_rejected_not_silently_dropped() -> None:
    bad = event(5)
    bad["event_type"] = "unknown"
    with pytest.raises(ValueError):
        match_events([], [bad])
