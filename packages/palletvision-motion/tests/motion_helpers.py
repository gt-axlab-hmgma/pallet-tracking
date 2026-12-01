from __future__ import annotations

import math

from palletvision_motion.calibration import Environment


def environment() -> Environment:
    s = math.sqrt(0.5)
    camera = dict(
        position=dict(x=0, y=10, z=-10),
        worldToCamera=[1, 0, 0, 0, 0, s, s, 0, 0, s, -s, -20 * s, 0, 0, 0, 1],
        projection=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, -0.2, 0, 0, -1, 0],
    )
    return Environment(
        1000,
        1000,
        camera,
        [
            dict(
                zoneId="z",
                worldCorners=[dict(x=x, y=0, z=z) for x, z in [(0, -5), (10, -5), (10, 5), (0, 5)]],
                imageCorners=[],
            )
        ],
    )
