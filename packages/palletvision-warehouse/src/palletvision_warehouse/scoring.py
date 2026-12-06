"""Identity-free, one-to-one event matching with explicit startup handling."""

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

Event = dict[str, Any]


def validate_event(event: Event) -> None:
    if event.get("event_type") not in ("enter", "exit"):
        raise ValueError("Event direction must be enter or exit")
    if not isinstance(event.get("object_type"), str) or not event["object_type"]:
        raise ValueError("Event needs an object type")
    if not isinstance(event.get("zone_id"), str) or not event["zone_id"]:
        raise ValueError("Event needs a zone")
    if not math.isfinite(float(event["time_seconds"])):
        raise ValueError("Event timestamp must be finite")


def rates(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        expected=tp + fn,
        logged=tp + fp,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def match_events(
    truth: list[Event], predicted: list[Event], tolerance: float = 2.0, startup_seconds: float = 1.0
) -> dict[str, Any]:
    """All unmatched predictions count; IDs and physical-item labels are ignored.

    Missed and matched indices refer to the supplied lists, including when startup
    records are excluded. Events at a clip cutoff are never dropped.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    if not math.isfinite(startup_seconds) or startup_seconds < 0:
        raise ValueError("Startup duration must be finite and nonnegative")
    for event in truth + predicted:
        validate_event(event)
    a: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    b: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for rows, groups in ((truth, a), (predicted, b)):
        for index, event in enumerate(rows):
            if event["time_seconds"] > startup_seconds:
                groups[(event["event_type"], event["object_type"], event["zone_id"])].append(index)
    pairs: list[tuple[int, int]] = []
    for key in sorted(a.keys() & b.keys()):
        x, y = a[key], b[key]
        dt = np.abs(
            np.array([truth[i]["time_seconds"] for i in x])[:, None]
            - np.array([predicted[j]["time_seconds"] for j in y])[None, :]
        )
        penalty = (min(len(x), len(y)) + 1) * tolerance + 1
        ii, jj = linear_sum_assignment(np.where(dt <= tolerance, dt, penalty))
        pairs.extend((x[i], y[j]) for i, j in zip(ii, jj, strict=True) if dt[i, j] <= tolerance)
    matched_truth = {i for i, _ in pairs}
    matched_prediction = {i for _, i in pairs}
    eligible_truth = {i for group in a.values() for i in group}
    eligible_predictions = {i for group in b.values() for i in group}
    scores = {}
    for kind in ("enter", "exit"):
        tp = sum(truth[i]["event_type"] == kind for i in matched_truth)
        actual = sum(truth[i]["event_type"] == kind for i in eligible_truth)
        logged = sum(predicted[i]["event_type"] == kind for i in eligible_predictions)
        scores[kind] = rates(tp, logged - tp, actual - tp)
    return dict(
        scores=scores,
        pairs=pairs,
        missed=sorted(eligible_truth - matched_truth),
        unmatched_predictions=sorted(eligible_predictions - matched_prediction),
        excluded_startup=dict(
            truth=len(truth) - len(eligible_truth),
            predicted=len(predicted) - len(eligible_predictions),
        ),
        tolerance_seconds=tolerance,
        startup_seconds=startup_seconds,
    )
