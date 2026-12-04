"""Train-only base-point regression using boxes and public camera calibration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class Environment:
    width: int
    height: int
    camera: dict[str, Any]
    zones: list[dict[str, Any]]
    metric: bool = True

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
        if not self.metric:
            return np.asarray(points, dtype=float).reshape(-1, 3)[:, [0, 2]]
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
        if not self.metric:
            return np.asarray(points, dtype=float).reshape(-1, 2)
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


def polynomial(x: Any) -> np.ndarray:
    x = np.asarray(x, float)
    a, b = np.triu_indices(x.shape[1])
    return np.column_stack((np.ones(len(x)), x, x[:, a] * x[:, b]))


class BaseEstimator:
    def __init__(self, mean: ArrayLike, scale: ArrayLike, weights: ArrayLike) -> None:
        self.mean = np.asarray(mean, dtype=float)
        self.scale = np.asarray(scale, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        if self.mean.ndim != 1 or self.scale.shape != self.mean.shape:
            raise ValueError("Base estimator requires matching feature vectors")
        dimension = len(self.mean)
        columns = 1 + dimension + dimension * (dimension + 1) // 2
        if self.weights.shape != (3, columns, 2):
            raise ValueError("Base estimator requires three class-conditioned point regressors")
        if not all(np.isfinite(a).all() for a in (self.mean, self.scale, self.weights)) or np.any(
            self.scale <= 0
        ):
            raise ValueError("Base estimator parameters must be finite with positive scales")

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, labels: np.ndarray) -> BaseEstimator:
        if x.ndim != 2 or y.shape != (len(x), 2) or labels.shape != (len(x),):
            raise ValueError("Calibration features, offsets and labels must have matching rows")
        if (
            not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or not np.isin(labels, [0, 1, 2]).all()
        ):
            raise ValueError("Calibration samples must be finite with valid class labels")
        mean, scale = (x.mean(axis=0), np.maximum(x.std(axis=0), 0.03))
        design = polynomial(np.clip((x - mean) / scale, -6, 6))
        weights = []
        for label in range(3):
            selected = labels == label
            a, b = (design[selected], y[selected])
            if len(a) < 50:
                raise ValueError("Insufficient training samples for one class")
            importance = np.ones(len(a))
            for _ in range(4):
                ridge = np.eye(a.shape[1]) * 10
                ridge[0, 0] = 0.01
                w = np.linalg.solve(
                    a.T @ (importance[:, None] * a) + ridge, a.T @ (importance[:, None] * b)
                )
                residual = np.linalg.norm(a @ w - b, axis=1)
                importance = np.minimum(1, 0.12 / np.maximum(residual, 1e-08))
            weights.append(w)
        return cls(mean, scale, weights)

    def offsets(self, x: Any, labels: Any) -> np.ndarray:
        design = polynomial(np.clip((x - self.mean) / self.scale, -6, 6))
        return np.asarray(
            np.clip(
                np.einsum("ni,nij->nj", design, self.weights[np.asarray(labels)]),
                [-0.65, -1.0],
                [0.65, 0.35],
            )
        )

    def points(self, env: Environment, boxes: ArrayLike, labels: ArrayLike) -> np.ndarray:
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        bottom = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
        return np.asarray(
            bottom + self.offsets(env.features(boxes), labels) * (boxes[:, 2:] - boxes[:, :2])
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(
            json.dumps(
                dict(
                    mean=self.mean.tolist(),
                    scale=self.scale.tolist(),
                    weights=self.weights.tolist(),
                ),
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: Path | str) -> BaseEstimator:
        return cls(**json.loads(Path(path).read_text()))
