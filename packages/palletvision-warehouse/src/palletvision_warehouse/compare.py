"""Bounded shared-frame comparison of conventional passage configurations."""

from __future__ import annotations

import dataclasses
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

from palletvision_motion.fast import FastPassageEngine
from palletvision_motion.passages import PassageConfig
from palletvision_motion.pixels import PixelMotionField
from palletvision_warehouse.artifacts import fingerprint, read_json, verify_inputs, write_json
from palletvision_warehouse.inputs import load_geometry
from palletvision_warehouse.replay import load_events
from palletvision_warehouse.scoring import match_events, rates

DEFAULT_VARIANTS: dict[str, dict[str, Any]] = {"fast": {}}


def _name(value: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError("Clip and variant names must be simple identifiers")


def compare(
    manifest: Path,
    out: Path,
    *,
    variants: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Decode each frame/compute classical flow once; retain only current state.

    Manifest clips contain tracks/video/truth and saved zones. Ground
    truth is loaded only after all variants finish a clip. No threshold search
    or promotion occurs here; variants are recorded before any scoring.
    """
    configs = {
        name: PassageConfig(**options)
        for name, options in (DEFAULT_VARIANTS if variants is None else variants).items()
    }
    manifest_before = fingerprint([manifest])
    clips = read_json(manifest)["clips"]
    if not configs or not clips or len({c["name"] for c in clips}) != len(clips):
        raise ValueError("Supply variants and uniquely named clips")
    paths = [manifest]
    for name in configs:
        _name(name)
    for clip in clips:
        _name(clip["name"])
        if "calibration" in clip:
            raise ValueError("Calibration inputs are no longer supported; supply saved image zones")
        for key in ("tracks", "video", "zones", "truth"):
            p = Path(clip[key])
            clip[key] = p if p.is_absolute() else manifest.parent / p
            paths.append(clip[key])
    # Capture implementation hashes, not just data inputs, for installed tools too.
    from palletvision_motion import fast, history, passages, pixels
    from palletvision_motion import geometry as image_geometry
    from palletvision_warehouse import artifacts, replay, scoring
    from palletvision_warehouse import inputs as input_module
    from palletvision_zones import boundary, geometry

    code = [
        Path(str(m.__file__))
        for m in (
            image_geometry,
            fast,
            history,
            passages,
            pixels,
            scoring,
            replay,
            artifacts,
            input_module,
            boundary,
            geometry,
        )
    ]
    paths += code + [Path(__file__)]
    inputs = fingerprint(paths)
    verify_inputs(manifest_before)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "plan.json").open("x") as reservation:
        if any(p.name != "plan.json" for p in out.iterdir()):
            raise FileExistsError("Use a fresh comparison output directory")
        reservation.write("{}\n")
    write_json(
        out / "plan.json",
        dict(
            variants={name: dataclasses.asdict(c) for name, c in configs.items()},
            inputs_sha256=inputs,
            manifest=str(manifest.resolve()),
            setups={c["name"]: "image-zones" for c in clips},
            scoring=dict(tolerance_seconds=2, startup_seconds=1, identity_free=True),
            note="No learned post-processing; truth follows replay; no automatic promotion.",
        ),
    )
    totals: dict[str, Counter[str]] = {k: Counter() for k in configs}
    seconds = {k: 0.0 for k in configs}
    completed: list[str] = []
    frames_total = 0
    previous_threads = cv2.getNumThreads()
    started = time.perf_counter()
    cv2.setNumThreads(2)
    try:
        for clip in clips:
            name = clip["name"]
            env = load_geometry(clip["zones"])
            engines = {k: FastPassageEngine(env, c) for k, c in configs.items()}
            emitted: dict[str, list[dict[str, Any]]] = {k: [] for k in configs}
            cap = cv2.VideoCapture(str(clip["video"]))
            if not cap.isOpened():
                cap.release()
                raise ValueError("Cannot open comparison video")
            previous = None
            boxes: list[list[float]] = []
            scale = 640 / max(env.width, env.height)
            frames = 0
            try:
                with clip["tracks"].open() as source:
                    for index, line in enumerate(source):
                        row = json.loads(line)
                        if row["frame_index"] != index:
                            raise ValueError("Track frames must be contiguous from zero")
                        ok, image = cap.read()
                        if not ok or image.shape[:2] != (env.height, env.width):
                            raise ValueError("Video/track/zone alignment differs")
                        gray = cv2.cvtColor(
                            cv2.resize(
                                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                            ),
                            cv2.COLOR_BGR2GRAY,
                        )
                        field = PixelMotionField(previous, gray, boxes, scale)
                        for key, engine in engines.items():
                            now = time.perf_counter()
                            events = engine.update(row["tracks"], row["time_seconds"], field)
                            seconds[key] += time.perf_counter() - now
                            for event in events:
                                event["frame_index"] = index
                            emitted[key].extend(events)
                        previous, boxes = gray, [r["xyxy"] for r in row["tracks"]]
                        frames += 1
                        if frames % 300 == 0:
                            write_json(
                                out / "status.json",
                                dict(phase="replay", clip=name, frame=frames, completed=completed),
                            )
                if frames == 0 or cap.read()[0]:
                    raise ValueError("Video and tracks must cover the complete same sequence")
            finally:
                cap.release()
            # Strict separation: annotated events never enter the engines above.
            truth = load_events(clip["truth"])
            evaluations = {}
            for key, events in emitted.items():
                evaluation = evaluations[key] = match_events(truth, events)
                for d in ("enter", "exit"):
                    totals[key].update({k: evaluation["scores"][d][k] for k in ("tp", "fp", "fn")})
            write_json(
                out / f"{name}.json",
                dict(
                    frames=frames,
                    setup="image-zones",
                    coordinate_space="image-pixels",
                    events=emitted,
                    evaluations=evaluations,
                    unresolved_at_cutoff={k: len(e.pending) for k, e in engines.items()},
                ),
            )
            completed.append(name)
            frames_total += frames
            result = dict(
                totals={k: rates(v["tp"], v["fp"], v["fn"]) for k, v in totals.items()},
                completed=completed,
                frames=frames_total,
                engine_ms_per_frame={k: s * 1000 / frames_total for k, s in seconds.items()},
                elapsed_seconds=time.perf_counter() - started,
                timing_scope=(
                    "Includes association/motion/geometry/events; "
                    "shared video decode and optical flow excluded."
                ),
            )
            write_json(out / "results.json", result)
        verify_inputs(inputs)
        write_json(
            out / "status.json",
            dict(phase="complete", completed=completed, frames=frames_total, inputs_verified=True),
        )
        return result
    except Exception as error:
        write_json(out / "status.json", dict(phase="failed", completed=completed, error=str(error)))
        raise
    finally:
        cv2.setNumThreads(previous_threads)
