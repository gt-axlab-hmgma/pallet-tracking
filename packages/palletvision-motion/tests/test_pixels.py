from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from palletvision_motion.history import MotionConfig
from palletvision_motion.pixels import PixelMotionField, VisualMotionEngine
from palletvision_zones.config import Zone

ZONE = Zone("z", ((0, 0), (100, 0), (100, 100), (0, 100)))


def textured() -> Any:
    image = np.zeros((120, 160), np.uint8)
    image[30:90, 30:90] = np.random.default_rng(7).integers(0, 256, (60, 60), dtype=np.uint8)
    return image


def test_stationary_pixels_are_static_even_when_the_box_jitters() -> None:
    image = textured()
    field = PixelMotionField(image, image, [[30, 30, 90, 90]], 1)
    result = field.measure([30, 30, 90, 90], [32, 28, 92, 88])
    assert result["state"] == "STATIONARY" and result["points"] >= 4


def test_translated_pallet_pixels_supply_directional_motion() -> None:
    image = textured()
    matrix = np.array([[1, 0, 6], [0, 1, 0]], dtype=np.float32)
    shifted = cv2.warpAffine(image, matrix, (160, 120))
    field = PixelMotionField(image, shifted, [[30, 30, 90, 90]], 1)
    result = field.measure([30, 30, 90, 90], [36, 30, 96, 90])
    assert result["state"] == "MOVING" and abs(result["dx"] - 6) < 0.5
    assert abs(result["dy"]) < 0.5


def test_missing_texture_is_unknown_not_proof_of_static() -> None:
    empty = np.zeros((100, 100), np.uint8)
    field = PixelMotionField(empty, empty, [[10, 10, 90, 90]], 1)
    assert field.measure([10, 10, 90, 90], [10, 10, 90, 90])["state"] == "UNKNOWN"


class Field:
    def __init__(self, state: Any) -> None:
        self.state = state

    def measure(self, a: Any, b: Any) -> Any:
        return dict(state=self.state, points=10, dx=5, dy=0)


def row(x: Any) -> Any:
    return dict(track_id=1, class_id=0, xyxy=[x - 5, 40, x + 5, 50])


def test_pixel_static_veto_prevents_rectangle_motion_events() -> None:
    engine = VisualMotionEngine([ZONE], MotionConfig(margin_fraction=0))
    for i, x in enumerate([-30, -25, -20, -15, -10, -5, -1, 5, 10]):
        assert engine.update([row(x)], i / 15, Field("STATIONARY")) == []


def test_a_stationary_pallet_can_later_move_and_exit() -> None:
    engine = VisualMotionEngine([ZONE], MotionConfig(margin_fraction=0))
    for i in range(10):
        assert engine.update([row(50)], i / 15, Field("STATIONARY")) == []
    events = []
    for j, x in enumerate(range(55, 116, 5), 10):
        events += engine.update([row(x)], j / 15, Field("MOVING"))
    assert sum(e["event_type"] == "exit" for e in events) == 1
