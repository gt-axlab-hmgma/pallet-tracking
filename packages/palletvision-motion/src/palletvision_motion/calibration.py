"""Train-only base-point regression using boxes and public camera calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Environment:
    width: int
    height: int
    camera: dict[str, Any]
    zones: list[dict[str, Any]]

    @classmethod
    def from_frame(cls, frame: Any) -> Environment:
        focus = set(frame.get("focusedZoneIds", []))
        return cls(
            frame["width"],
            frame["height"],
            frame["camera"],
            [
                {k: z[k] for k in ("zoneId", "worldCorners", "imageCorners")}
                for z in frame["zones"]
                if not focus or z["zoneId"] in focus
            ],
        )

    def project(self, points: Any) -> np.ndarray:
        points = np.asarray(points, float).reshape(-1, 3)
        homogeneous = np.column_stack((points, np.ones(len(points))))
        view = np.asarray(self.camera["worldToCamera"]).reshape(4, 4)
        projection = np.asarray(self.camera["projection"]).reshape(4, 4)
        clip = homogeneous @ (projection @ view).T
        ndc = clip[:, :2] / clip[:, 3, None]
        return np.column_stack(
            ((ndc[:, 0] + 1) * self.width / 2, (1 - ndc[:, 1]) * self.height / 2)
        )

    def floor(self, points: Any) -> np.ndarray:
        matrix = np.asarray(self.camera["projection"]).reshape(4, 4) @ np.asarray(
            self.camera["worldToCamera"]
        ).reshape(4, 4)
        homography = np.array(
            [
                (matrix[0] + matrix[3]) * self.width / 2,
                (matrix[3] - matrix[1]) * self.height / 2,
                matrix[3],
            ]
        )[:, [0, 2, 3]]
        points = np.asarray(points, float).reshape(-1, 2)
        result = np.column_stack((points, np.ones(len(points)))) @ np.linalg.inv(homography).T
        return np.asarray(result[:, :2] / result[:, 2, None])

    def features(self, boxes: Any) -> np.ndarray:
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        size = boxes[:, 2:] - boxes[:, :2]
        centre = (boxes[:, 2:] + boxes[:, :2]) / 2
        projection = np.asarray(self.camera["projection"]).reshape(4, 4)
        view = np.asarray(self.camera["worldToCamera"]).reshape(4, 4)
        values = np.column_stack(
            (
                centre[:, 0] / self.width,
                centre[:, 1] / self.height,
                size[:, 0] / self.width,
                size[:, 1] / self.height,
                np.clip(np.log(size[:, 0] / size[:, 1]), -3, 3),
            )
        )
        constants = [
            projection[0, 0],
            projection[1, 1],
            projection[0, 2],
            projection[1, 2],
            view[2, 1],
            self.camera["position"]["y"] / 20,
        ]
        return np.column_stack((values, np.tile(constants, (len(boxes), 1))))
