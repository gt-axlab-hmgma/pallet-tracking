import numpy as np
from motion_helpers import environment

from palletvision_motion.calibration import Environment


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
    assert set(vars(extracted)) == {"width", "height", "camera", "zones"}
