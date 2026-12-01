import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from palletvision_motion.calibration import Environment
from palletvision_warehouse.artifacts import read_json, write_json
from palletvision_warehouse.cli import main
from palletvision_warehouse.replay import load_events, replay
from palletvision_warehouse.review import review


def inputs(folder: Path) -> tuple[Path, Path, Path]:
    folder.mkdir()
    s = math.sqrt(0.5)
    camera = dict(
        position=dict(x=0, y=10, z=-10),
        worldToCamera=[1, 0, 0, 0, 0, s, s, 0, 0, s, -s, -20 * s, 0, 0, 0, 1],
        projection=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, -0.2, 0, 0, -1, 0],
    )
    zones = [
        dict(
            zoneId="z",
            worldCorners=[dict(x=x, y=0, z=z) for x, z in [(0, -5), (10, -5), (10, 5), (0, 5)]],
            imageCorners=[],
        )
    ]
    env = Environment(320, 240, camera, zones)
    video, tracks, calibration = (
        folder / "clip.avi",
        folder / "tracks.jsonl",
        folder / "camera.json",
    )
    write_json(calibration, dict(width=320, height=240, camera=camera, zones=zones))
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 15, (320, 240))
    assert writer.isOpened()
    try:
        with tracks.open("w") as handle:
            for i in range(25):
                point = env.project([[-2 + 0.2 * i, 0, 0]])[0]
                row: dict[str, Any] = dict(
                    track_id=1,
                    class_id=0,
                    xyxy=[
                        float(point[0] - 10),
                        float(point[1] - 20),
                        float(point[0] + 10),
                        float(point[1]),
                    ],
                )
                handle.write(
                    json.dumps(dict(frame_index=i, time_seconds=i / 15, tracks=[row])) + "\n"
                )
                writer.write(np.zeros((240, 320, 3), np.uint8))
    finally:
        writer.release()
    return tracks, video, calibration


def test_replay_defaults_fast_and_records_the_complete_stream(tmp_path: Path) -> None:
    tracks, video, calibration = inputs(tmp_path / "input")
    out = tmp_path / "run"
    result = replay(tracks, video, calibration, out, box_bottom=True)
    assert result["phase"] == "complete" and result["frames"] == 25
    assert read_json(out / "plan.json")["mode"] == "fast"
    events = load_events(out / "events.jsonl")
    assert len(events) == 1 and events[0]["event_type"] == "enter"
    assert review(out).exists()
    with pytest.raises(FileExistsError):
        replay(tracks, video, calibration, out, box_bottom=True)


def test_score_cli_keeps_false_records_and_cutoff_misses(tmp_path: Path) -> None:
    truth, predicted, out = tmp_path / "truth.json", tmp_path / "pred.json", tmp_path / "score.json"
    event = dict(event_type="exit", object_type="B", zone_id="z", time_seconds=119.93)
    write_json(truth, [event])
    write_json(predicted, [])
    main(["score", "--truth", str(truth), "--events", str(predicted), "--out", str(out)])
    assert read_json(out)["scores"]["exit"]["fn"] == 1
