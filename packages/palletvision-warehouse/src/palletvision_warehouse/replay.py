"""Replay saved model tracks through the default movement logger, without labels."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2

from palletvision_motion.fast import FastPassageEngine
from palletvision_motion.passages import PassageConfig
from palletvision_motion.pixels import PixelMotionField
from palletvision_warehouse.artifacts import fingerprint, read_json, verify_inputs, write_json
from palletvision_warehouse.inputs import load_geometry


def replay(
    tracks: Path,
    video: Path,
    out: Path,
    *,
    zones: Path,
    mode: str = "fast",
) -> dict[str, Any]:
    if mode not in ("fast", "confirmed"):
        raise ValueError("Mode must be fast or confirmed")
    geometry = load_geometry(zones)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != "supervisor.log" for p in out.iterdir()):
        raise FileExistsError("Use a fresh replay output directory")
    # Exclusive creation prevents two launchers from claiming the same output.
    with (out / "plan.json").open("x") as reservation:
        reservation.write("{}\n")
    config = (PassageConfig if mode == "fast" else PassageConfig.confirmed)()
    paths = [tracks, video, zones]
    inputs = fingerprint(paths)
    write_json(
        out / "plan.json",
        dict(
            mode=mode,
            setup="image-zones",
            coordinate_space="image-pixels",
            config=dataclasses.asdict(config),
            inputs_sha256=inputs,
            video=str(video.resolve()),
            tracks=str(tracks.resolve()),
            note="Only predictions, video pixels and supplied zone geometry enter the logger.",
        ),
    )
    engine = FastPassageEngine(geometry, config)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        write_json(out / "status.json", dict(phase="failed", error="Cannot open video"))
        raise ValueError("Cannot open source video")
    previous = None
    previous_boxes: list[Sequence[float]] = []
    scale = 640 / max(geometry.width, geometry.height)
    frames = events_count = 0
    cv2.setNumThreads(2)
    try:
        with tracks.open() as source, (out / "events.jsonl").open("w") as target:
            for index, line in enumerate(source):
                row = json.loads(line)
                if row["frame_index"] != index:
                    raise ValueError("Track frame indices must be contiguous from zero")
                ok, image = cap.read()
                if not ok:
                    raise ValueError("Video ended before the saved track sequence")
                if image.shape[:2] != (geometry.height, geometry.width):
                    raise ValueError("Video dimensions do not match the saved zones")
                gray = cv2.cvtColor(
                    cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                field = PixelMotionField(previous, gray, previous_boxes, scale)
                events = engine.update(row["tracks"], row["time_seconds"], field)
                for event in events:
                    event["frame_index"] = index
                target.write(
                    json.dumps(
                        dict(frame_index=index, time_seconds=row["time_seconds"], events=events),
                        allow_nan=False,
                    )
                    + "\n"
                )
                previous, previous_boxes = gray, [r["xyxy"] for r in row["tracks"]]
                frames += 1
                events_count += len(events)
                if frames % 300 == 0:
                    write_json(
                        out / "status.json",
                        dict(phase="replay", frames=frames, events=events_count),
                    )
            if frames == 0 or cap.read()[0]:
                raise ValueError(
                    "Video and saved tracks must cover the same complete frame sequence"
                )
        verify_inputs(inputs)
        result = dict(
            phase="complete",
            setup="image-zones",
            coordinate_space="image-pixels",
            frames=frames,
            events=events_count,
            unresolved_at_cutoff=len(engine.pending),
            diagnostics=dict(engine.diagnostics),
            inputs_verified=True,
        )
        write_json(out / "status.json", result)
        return result
    except Exception as error:
        write_json(out / "status.json", dict(phase="failed", frames=frames, error=str(error)))
        raise
    finally:
        cap.release()


def load_events(path: Path) -> list[dict[str, Any]]:
    """Read a flat JSON event list or one JSONL frame record per line."""
    if path.suffix == ".json":
        value = read_json(path)
        if not isinstance(value, list):
            raise ValueError("Expected a JSON list of events")
        return [dict(row) for row in value]
    events: list[dict[str, Any]] = []
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            events.extend(row.get("events", [row]))
    return events
