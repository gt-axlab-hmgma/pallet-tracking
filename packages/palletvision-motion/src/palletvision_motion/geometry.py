"""Image dimensions, drawn polygons and class-independent box reference points."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from palletvision_zones.config import Zone
from palletvision_zones.geometry import validate_polygon


@dataclass(frozen=True)
class ImageGeometry:
    """All coordinates are source-image pixels; no physical camera model is used."""

    width: int
    height: int
    zones: Sequence[Zone]

    def __post_init__(self) -> None:
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in (self.width, self.height)
        ):
            raise ValueError("Image dimensions must be positive integers")
        object.__setattr__(self, "zones", tuple(self.zones))
        if len({z.id for z in self.zones}) != len(self.zones):
            raise ValueError("Zone IDs must be unique")
        for zone in self.zones:
            validate_polygon(zone.polygon)

    @staticmethod
    def box_points(boxes: ArrayLike) -> np.ndarray:
        """Bottom-middle image references, not reconstructed physical contact points."""
        points = np.asarray(boxes, dtype=float)
        if points.size == 0:
            return np.empty((0, 2))
        if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
            raise ValueError("Expected finite N x 4 boxes")
        if np.any(points[:, 2:] <= points[:, :2]):
            raise ValueError("Boxes must have positive width and height")
        return np.column_stack(((points[:, 0] + points[:, 2]) / 2, points[:, 3]))
