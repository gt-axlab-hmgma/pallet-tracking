from pathlib import Path

import pytest

from palletvision_infer.cli import main
from palletvision_motion.engine import ZoneEngine
from palletvision_motion.geometry import ImageGeometry
from palletvision_zones.config import Zone


@pytest.mark.parametrize("option", ["--base-estimator", "--calibration"])
def test_retired_positioning_options_are_rejected(tmp_path: Path, option: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--source", "0", option, str(tmp_path / "weights.json")])
    assert error.value.code == 2


def test_positioning_trajectory_does_not_depend_on_pallet_class() -> None:
    env = ImageGeometry(320, 200, [Zone("z", ((100, 0), (200, 0), (200, 100), (100, 100)))])
    outputs = []
    for label in range(3):
        engine = ZoneEngine.from_geometry(env)
        events = []
        for i in range(22):
            x = 30 + 6 * i
            events += engine.update_rows(
                [dict(track_id=1, class_id=label, xyxy=[x - 5, 40, x + 5, 50])], i / 15
            )
        outputs.append(
            [(e["event_type"], e["zone_id"], e["time_seconds"], e["image_point"]) for e in events]
        )
    assert outputs[0] and outputs[0] == outputs[1] == outputs[2]
