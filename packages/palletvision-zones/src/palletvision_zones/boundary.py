"""Distance to a zone boundary, shared by movement-history components."""

import math

from palletvision_zones.geometry import Point


def boundary_distance(point: Point, polygon: tuple[Point, ...]) -> float:
    distances = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        u = max(0.0, min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2))
        distances.append(math.hypot(point[0] - a[0] - u * dx, point[1] - a[1] - u * dy))
    return min(distances)
