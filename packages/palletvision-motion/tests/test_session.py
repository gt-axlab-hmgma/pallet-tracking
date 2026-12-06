import numpy as np
import pytest

from palletvision_motion.engine import ZoneEngine
from palletvision_motion.geometry import ImageGeometry
from palletvision_motion.session import PassageSession
from palletvision_zones.config import Zone
from palletvision_zones.types import Track

ZONE = Zone("z", ((100, 0), (200, 0), (200, 100), (100, 100)))


def test_image_zone_default_logs_observed_movement_once() -> None:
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


def test_session_uses_only_image_geometry() -> None:
    env = ImageGeometry(320, 200, [ZONE])
    assert env.width == 320 and env.height == 200
    assert env.zones == (ZONE,)
    assert PassageSession(env).mode == "fast"


def test_frame_dimensions_must_match_saved_geometry() -> None:
    session = PassageSession(ImageGeometry(320, 200, [ZONE]))
    with pytest.raises(ValueError, match="dimensions"):
        session.update([], 0, np.zeros((20, 20, 3), np.uint8))
