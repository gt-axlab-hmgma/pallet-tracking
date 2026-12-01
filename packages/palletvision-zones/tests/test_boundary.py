import pytest

from palletvision_zones.boundary import boundary_distance

SQUARE = ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))


@pytest.mark.parametrize(
    "point, expected", [((50, 50), 50), ((0, 50), 0), ((-3, -4), 5), ((120, 60), 20)]
)
def test_distance_uses_nearest_segment_or_corner(
    point: tuple[float, float], expected: float
) -> None:
    assert boundary_distance(point, SQUARE) == pytest.approx(expected)
    assert boundary_distance(point, tuple(reversed(SQUARE))) == pytest.approx(expected)
