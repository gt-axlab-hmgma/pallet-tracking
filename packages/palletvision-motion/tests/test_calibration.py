import numpy as np
import pytest
from motion_helpers import environment

from palletvision_motion.calibration import BaseEstimator, Environment


def test_camera_floor_roundtrip() -> None:
    env = environment()
    world = np.array([[-2, 0, -3], [0, 0, 0], [2, 0, 3]])
    assert np.allclose(env.floor(env.project(world)), world[:, [0, 2]], atol=1e-08)


def test_environment_excludes_all_carrier_and_vehicle_labels() -> None:
    env = environment()
    frame = dict(
        width=env.width,
        height=env.height,
        camera=env.camera,
        zones=env.zones,
        carriers=[dict(instanceId=42)],
        props=[dict(vehicleId=7)],
    )
    extracted = Environment.from_frame(frame)
    assert set(vars(extracted)) == {"width", "height", "camera", "zones", "metric"}


def test_train_only_estimator_learns_known_offsets() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(300, 11))
    labels = np.arange(300) % 3
    y = np.column_stack((np.zeros(300), -0.2 + 0.02 * x[:, 0]))
    estimator = BaseEstimator.fit(x, y, labels)
    assert np.median(np.linalg.norm(estimator.offsets(x, labels) - y, axis=1)) < 0.01


def test_base_estimator_rejects_nonfinite_samples() -> None:
    with pytest.raises(ValueError, match="finite"):
        BaseEstimator.fit(np.full((150, 11), np.nan), np.zeros((150, 2)), np.arange(150) % 3)


def test_base_estimator_rejects_invalid_parameter_shapes() -> None:
    with pytest.raises(ValueError, match="regressors"):
        BaseEstimator(np.zeros(11), np.ones(11), np.zeros((3, 2, 2)))
