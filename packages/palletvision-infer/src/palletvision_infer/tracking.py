"""Detection, ByteTrack and default fast passage logging on ordinary video sources."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from palletvision_events.record import EventFactory
from palletvision_infer.detections import Detections, Detector
from palletvision_infer.media.frame_source import FrameSource
from palletvision_infer.media.overlay import draw
from palletvision_motion.calibration import BaseEstimator, Environment
from palletvision_motion.engine import ZoneEngine
from palletvision_motion.session import image_environment
from palletvision_track.bytetrack import ByteTracker, TrackerConfig
from palletvision_track.track import Track
from palletvision_zones.config import ZoneConfig
from palletvision_zones.types import Transition

CLASSES = ("pallet_type_a", "pallet_type_b", "pallet_type_c")


def tracked_rows(
    tracks: list[Track], detections: Detections, remembered: dict[int, int]
) -> list[dict[str, Any]]:
    """Assign current class observations one-to-one; retain types through brief gaps."""
    if tracks and len(detections):
        a = np.array([t.box for t in tracks])
        b = detections.boxes
        lo, hi = (
            np.maximum(a[:, None, :2], b[None, :, :2]),
            np.minimum(a[:, None, 2:], b[None, :, 2:]),
        )
        inter = np.prod(np.maximum(0, hi - lo), axis=2)
        union = (
            np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None]
            + np.prod(b[:, 2:] - b[:, :2], axis=1)[None, :]
            - inter
        )
        iou = inter / np.maximum(union, 1e-6)
        ii, jj = linear_sum_assignment(np.where(iou >= 0.1, 1 - iou, 1e6))
        for i, j in zip(ii, jj, strict=True):
            if iou[i, j] >= 0.1:
                remembered[tracks[i].track_id] = int(detections.classes[j])
    return [
        dict(track_id=t.track_id, class_id=remembered[t.track_id], xyxy=[float(v) for v in t.box])
        for t in tracks
        if t.track_id in remembered
    ]


def run_tracked(
    source: int | str | Path,
    detector: Detector,
    events_path: Path,
    *,
    zone_config: ZoneConfig | None = None,
    environment: Environment | None = None,
    estimator: BaseEstimator | None = None,
    mode: str = "fast",
    fps: float = 15,
    out_path: Path | None = None,
    traces_path: Path | None = None,
    class_names: tuple[str, ...] = CLASSES,
    camera_id: str = "cam01",
    device_id: str = "local",
    show: bool = False,
    tracker_config: TrackerConfig | None = None,
) -> dict[str, Any]:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Processing rate must be finite and positive")
    if environment is None and zone_config is None:
        raise ValueError("Movement logging requires zones or camera calibration")
    if any(re.fullmatch(r"[a-z0-9_]+", name) is None for name in class_names):
        raise ValueError("Event class names must use lowercase letters, digits and underscores")
    trace = traces_path or events_path.with_suffix(".tracks.jsonl")
    paths = [events_path, trace] + ([out_path] if out_path else [])
    if len({p.resolve() for p in paths}) != len(paths) or any(p.exists() for p in paths):
        raise FileExistsError("Choose distinct new event, trace and annotated-video output paths")
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
    tracker = ByteTracker(
        tracker_config
        or TrackerConfig(
            high_thresh=0.2, low_thresh=0.05, max_time_lost=max(1, round(4 * fps)), fuse_score=False
        )
    )
    remembered: dict[int, int] = {}
    factory = EventFactory(device_id, camera_id, "model")
    session: ZoneEngine | None = None
    writer: cv2.VideoWriter | None = None
    count = emitted = 0
    try:
        with (
            FrameSource(source, fps=fps) as frames,
            events_path.open("x") as target,
            trace.open("x") as audit,
        ):
            for frame in frames:
                if session is None:
                    height, width = frame.image.shape[:2]
                    env = environment or image_environment(
                        width, height, zone_config.zones if zone_config else []
                    )
                    if zone_config is not None and zone_config.image_size != (width, height):
                        raise ValueError("Zone configuration dimensions do not match the source")
                    session = ZoneEngine.from_environment(
                        env, estimator, mode=mode, class_names=class_names
                    )
                detected = detector.detect(frame.image)
                if np.any(detected.classes < 0) or np.any(detected.classes >= len(class_names)):
                    raise ValueError("Model class IDs exceed the configured event class mapping")
                seen = tracker.update(count + 1, detected.boxes, detected.scores)
                rows = tracked_rows(seen, detected, remembered)
                events = session.update_rows(rows, frame.timestamp_s, frame.image)
                for event in events:
                    transition = Transition(
                        event["event_type"],
                        event["zone_id"],
                        event["input_track_id"],
                        event["object_type"],
                    )
                    target.write(json.dumps(factory.make(transition).to_dict()) + "\n")
                audit.write(
                    json.dumps(
                        dict(
                            frame_index=count,
                            source_frame_index=frame.index,
                            time_seconds=frame.timestamp_s,
                            tracks=rows,
                            events=events,
                        )
                    )
                    + "\n"
                )
                for track_id in tracker.removed_ids:
                    remembered.pop(track_id, None)
                emitted += len(events)
                annotated = draw(frame.image, detected)
                if out_path is not None:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        out_fps = frames.effective_fps or fps
                        writer = cv2.VideoWriter(
                            str(out_path), cv2.VideoWriter.fourcc(*"mp4v"), out_fps, (w, h)
                        )
                        if not writer.isOpened():
                            raise OSError("Cannot open annotated-video output")
                    writer.write(annotated)
                if show:
                    cv2.imshow("palletvision", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                count += 1
        return dict(
            frames=count,
            events=emitted,
            mode=mode,
            camera_id=camera_id,
            positioning="learned-base" if estimator else "box-bottom",
            metric_calibration=environment is not None,
            unresolved_at_cutoff=session.pending_count if session else 0,
        )
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
