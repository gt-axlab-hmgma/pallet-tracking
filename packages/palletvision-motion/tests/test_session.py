import numpy as np
import pytest

from palletvision_motion.calibration import BaseEstimator
from palletvision_motion.engine import ZoneEngine
from palletvision_motion.session import PassageSession, image_environment
from palletvision_zones.config import Zone
from palletvision_zones.types import Track

ZONE = Zone("z", ((100, 0), (200, 0), (200, 100), (100, 100)))


def test_uncalibrated_default_logs_observed_movement_once() -> None:
    adapter = ZoneEngine([ZONE], (320, 200), fps=15)
    events = []
    for i in range(22):
        x = 30 + 6 * i
        events += adapter.update([Track(1, "pallet_unknown", (x - 5, 40, x + 5, 50))], i / 15)
    assert len(events) == 1 and events[0].event_type == "enter"
    assert adapter.zones_of(1) == ["z"]
    assert adapter.update([]) == []
    adapter.reset()
    assert adapter.update([Track(2, "pallet_unknown", (140, 40, 150, 50))]) == []


def test_image_coordinates_are_explicitly_nonmetric() -> None:
    env = image_environment(320, 200, [ZONE])
    assert env.metric is False
    assert np.array_equal(env.floor([[10, 20]]), [[10, 20]])
    assert PassageSession(env).mode == "fast"


def test_estimator_requires_metric_camera_geometry() -> None:
    estimator = BaseEstimator(np.zeros(11), np.ones(11), np.zeros((3, 78, 2)))
    with pytest.raises(ValueError, match="metric"):
        PassageSession(image_environment(320, 200, [ZONE]), estimator)


def test_frame_dimensions_must_match_calibration() -> None:
    session = PassageSession(image_environment(320, 200, [ZONE]))
    with pytest.raises(ValueError, match="dimensions"):
        session.update([], 0, np.zeros((20, 20, 3), np.uint8))
