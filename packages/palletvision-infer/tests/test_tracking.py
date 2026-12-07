import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from palletvision_infer.detections import Detections
from palletvision_infer.tracking import run_tracked
from palletvision_zones.config import Zone, ZoneConfig


class Moving:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, image: np.ndarray) -> Detections:
        x = 35 + 3 * self.calls
        self.calls += 1
        return Detections(
            np.array([[x - 10, 30, x + 10, 60]], dtype=np.float32),
            np.array([0.95], dtype=np.float32),
            np.array([1], dtype=np.int64),
        )


def test_video_logs_one_actual_crossing_and_keeps_source_time(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter.fourcc(*"mp4v"), 15, (160, 100))
    for _ in range(30):
        writer.write(np.zeros((100, 160, 3), dtype=np.uint8))
    writer.release()
    zones = ZoneConfig(
        "cam01", (160, 100), (Zone("right", ((80, 0), (160, 0), (160, 100), (80, 100))),)
    )
    events = tmp_path / "events.jsonl"
    summary = run_tracked(source, Moving(), events, zone_config=zones)
    assert summary["mode"] == "fast"
    assert summary["frames"] == 30
    records = [json.loads(line) for line in events.read_text().splitlines()]
    assert [(e["event_type"], e["zone_id"], e["object_type"]) for e in records] == [
        ("enter", "right", "pallet_type_b")
    ]
    traces = [
        json.loads(line) for line in events.with_suffix(".tracks.jsonl").read_text().splitlines()
    ]
    assert traces[-1]["time_seconds"] == pytest.approx(29 / 15)
    assert sum(len(r["events"]) for r in traces) == 1
    with pytest.raises(FileExistsError):
        run_tracked(source, Moving(), events, zone_config=zones)
