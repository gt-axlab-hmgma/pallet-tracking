import numpy as np
import pytest

from palletvision_motion.geometry import ImageGeometry
from palletvision_zones.config import Zone


def test_geometry_contains_only_image_dimensions_and_drawn_zones() -> None:
    zone = Zone("z", ((10, 10), (200, 10), (200, 200)))
    geometry = ImageGeometry(320, 240, [zone])
    assert geometry.zones == (zone,)
    assert not hasattr(geometry, "camera")
    assert not hasattr(geometry, "project")
    assert not hasattr(geometry, "floor")


def test_box_reference_needs_no_class_or_physical_dimensions() -> None:
    assert np.array_equal(
        ImageGeometry.box_points([[10, 20, 30, 80], [1, 2, 101, 202]]), [[20, 80], [51, 202]]
    )
    assert ImageGeometry.box_points([]).shape == (0, 2)


@pytest.mark.parametrize("boxes", [[[10, 20, 5, 80]], [[0, 0, np.inf, 1]], [[1, 2, 3]]])
def test_invalid_boxes_are_rejected(boxes: list[list[float]]) -> None:
    with pytest.raises(ValueError):
        ImageGeometry.box_points(boxes)


@pytest.mark.parametrize("width,height", [(0, 240), (320, -1), (True, 240), (320.5, 240)])
def test_invalid_frame_dimensions_are_rejected(width: int, height: int) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        ImageGeometry(width, height, [])


def test_duplicate_or_degenerate_zones_are_rejected() -> None:
    zone = Zone("z", ((10, 10), (200, 10), (200, 200)))
    with pytest.raises(ValueError, match="unique"):
        ImageGeometry(320, 240, [zone, zone])
    with pytest.raises(ValueError):
        ImageGeometry(320, 240, [Zone("bad", ((0, 0), (1, 0), (2, 0)))])
