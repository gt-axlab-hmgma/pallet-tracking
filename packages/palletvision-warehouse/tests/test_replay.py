import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from palletvision_warehouse.artifacts import read_json, write_json
from palletvision_warehouse.cli import main
from palletvision_warehouse.replay import load_events, replay
from palletvision_warehouse.review import review
from palletvision_zones.config import Zone, ZoneConfig, save_config


def inputs(folder: Path, *, three: bool = False) -> tuple[Path, Path, Path]:
    folder.mkdir()
    tracks, video, zones = folder / "tracks.jsonl", folder / "clip.avi", folder / "zones.yaml"
    polygons = (
        (
            Zone("one", ((100, 0), (150, 0), (150, 240), (100, 240))),
            Zone("two", ((150, 0), (200, 0), (200, 240), (150, 240))),
            Zone("three", ((200, 0), (260, 0), (260, 240), (200, 240))),
        )
        if three
        else (Zone("z", ((100, 0), (200, 0), (200, 240), (100, 240))),)
    )
    save_config(ZoneConfig("cam01", (320, 240), polygons), zones)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 15, (320, 240))
    assert writer.isOpened()
    try:
        with tracks.open("w") as handle:
            for i in range(45 if three else 25):
                x = (20 if three else 0) + i * 6
                handle.write(
                    json.dumps(
                        dict(
                            frame_index=i,
                            time_seconds=i / 15,
                            tracks=[dict(track_id=1, class_id=0, xyxy=[x - 5, 40, x + 5, 50])],
                        )
                    )
                    + "\n"
                )
                writer.write(np.zeros((240, 320, 3), np.uint8))
    finally:
        writer.release()
    return tracks, video, zones


def image_inputs(folder: Path) -> tuple[Path, Path, Path]:
    return inputs(folder, three=True)


def test_replay_defaults_fast_and_records_the_complete_stream(tmp_path: Path) -> None:
    tracks, video, zones = inputs(tmp_path / "input")
    out = tmp_path / "run"
    result = replay(tracks, video, out, zones=zones)
    assert result["phase"] == "complete" and result["frames"] == 25
    assert read_json(out / "plan.json")["mode"] == "fast"
    events = load_events(out / "events.jsonl")
    assert len(events) == 1 and events[0]["event_type"] == "enter"
    assert review(out).exists()
    with pytest.raises(FileExistsError):
        replay(tracks, video, out, zones=zones)


def test_score_cli_keeps_false_records_and_cutoff_misses(tmp_path: Path) -> None:
    truth, predicted, out = tmp_path / "truth.json", tmp_path / "pred.json", tmp_path / "score.json"
    event = dict(event_type="exit", object_type="B", zone_id="z", time_seconds=119.93)
    write_json(truth, [event])
    write_json(predicted, [])
    main(["score", "--truth", str(truth), "--events", str(predicted), "--out", str(out)])
    assert read_json(out)["scores"]["exit"]["fn"] == 1


def test_minimum_setup_cli_replays_three_zones_without_camera_geometry(tmp_path: Path) -> None:
    tracks, video, zones = image_inputs(tmp_path / "image-input")
    out = tmp_path / "minimum"
    main(
        [
            "replay",
            "--tracks",
            str(tracks),
            "--video",
            str(video),
            "--zones",
            str(zones),
            "--out",
            str(out),
        ]
    )
    result = read_json(out / "status.json")
    assert result["phase"] == "complete" and result["frames"] == 45
    assert result["setup"] == "image-zones" and result["coordinate_space"] == "image-pixels"
    events = load_events(out / "events.jsonl")
    assert [(e["event_type"], e["zone_id"]) for e in events] == [
        ("enter", "one"),
        ("exit", "one"),
        ("enter", "two"),
        ("exit", "two"),
        ("enter", "three"),
        ("exit", "three"),
    ]
    assert read_json(out / "plan.json")["setup"] == "image-zones"


@pytest.mark.parametrize("command", ["calibrate-camera", "fit-base"])
def test_removed_calibration_commands_are_rejected(command: str) -> None:
    with pytest.raises(SystemExit) as error:
        main([command, "--help"])
    assert error.value.code == 2


def test_replay_requires_zones_and_rejects_retired_calibration(tmp_path: Path) -> None:
    tracks, video, zones = image_inputs(tmp_path / "image-input")
    out = tmp_path / "bad"
    arguments = ["replay", "--tracks", str(tracks), "--video", str(video), "--out", str(out)]
    for extra in [
        [],
        ["--calibration", str(zones)],
        ["--zones", str(zones), "--calibration", str(zones)],
    ]:
        with pytest.raises(SystemExit) as error:
            main(arguments + extra)
        assert error.value.code == 2
    with pytest.raises(TypeError):
        retired: dict[str, Any] = {"calibration": zones}
        replay(tracks, video, out, zones=zones, **retired)
    assert not out.exists()
