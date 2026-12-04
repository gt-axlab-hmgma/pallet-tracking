"""Fit floor-contact regression from disjoint original detector TRAIN worlds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from palletvision_motion.calibration import BaseEstimator, Environment
from palletvision_warehouse.artifacts import sha256, write_json


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def fit_base(
    manifest_path: Path,
    out: Path,
    *,
    fit_worlds: int = 1800,
    holdout_worlds: int = 300,
    seed: int = 20261201,
) -> dict[str, Any]:
    if fit_worlds < 1 or holdout_worlds < 1:
        raise ValueError("Both train-derived world groups must be nonempty")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh calibration output directory")
    out.mkdir(parents=True, exist_ok=True)
    manifest = read(manifest_path)
    rows = [r for r in manifest if r["split"] == "train"]
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Calibration requires one image per training world")
    if len(rows) < fit_worlds + holdout_worlds:
        raise ValueError("Insufficient original TRAIN worlds for disjoint calibration groups")
    rows.sort(key=lambda r: (r["seed"], r["image"]))
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(rows))[: fit_worlds + holdout_worlds]
    chosen = [rows[i] for i in indices]
    settings = {}
    records = []
    for i, row in enumerate(chosen):
        raw = Path(row["source_run"])
        if not raw.is_absolute():
            raw = manifest_path.parent / raw
        if str(raw) not in settings:
            settings[str(raw)] = read(raw / "settings.json")["seed"]
        path = raw / f"metadata/scene_{row['seed'] - settings[str(raw)]:04d}.json"
        records.append(
            dict(
                path=str(path),
                seed=row["seed"],
                role="fit" if i < fit_worlds else "calibration_holdout",
                sha256=sha256(path),
            )
        )
    write_json(
        out / "base-training-plan.json",
        dict(
            seed=seed,
            fit_worlds=fit_worlds,
            calibration_holdout_worlds=holdout_worlds,
            parent_manifest=str(manifest_path),
            parent_manifest_sha256=sha256(manifest_path),
            worlds=records,
            source_roles=(
                "Only original detector TRAIN worlds; "
                "no detector val/test or inference-clip pallet labels."
            ),
            features=(
                "Class-conditioned quadratic regression on image box and camera calibration; "
                "no object ID, motion role, true dimensions or position at inference."
            ),
            labels="Training only: projected floor point at carrier x,z and world y=0.",
            settings=dict(
                ridge=10,
                huber=0.12,
                irls_iterations=4,
                training_box_jitter=0.03,
                maximum_fit_observations=120000,
                inference_offset_clip=[[-0.65, -1.0], [0.65, 0.35]],
            ),
        ),
    )
    data: dict[str, list[list[np.ndarray]]] = {
        k: [[], [], [], []] for k in ("fit", "calibration_holdout")
    }
    excluded = 0
    for i, record in enumerate(records):
        frame = read(Path(record["path"]))
        if frame["seed"] != record["seed"]:
            raise ValueError("Source metadata seed differs from the training manifest")
        env = Environment.from_frame(frame)
        raw_boxes: list[list[float]] = []
        carrier_labels: list[int] = []
        positions: list[list[float]] = []
        for carrier in frame["carriers"]:
            box = carrier["bbox"]
            if len(box) != 4 or carrier["visiblePixels"] < 80:
                continue
            x, y, w, h = box
            if min(w, h) < 8 or min(x, y, env.width - x - w, env.height - y - h) < 4:
                continue
            raw_boxes.append([x, y, x + w, y + h])
            carrier_labels.append(carrier["classId"])
            p = carrier["position"]
            positions.append([p["x"], 0, p["z"]])
        if raw_boxes:
            boxes = np.asarray(raw_boxes, float)
            points = env.project(positions)
            if record["role"] == "fit":
                size = boxes[:, 2:] - boxes[:, :2]
                jitter = rng.normal(0, 0.03, boxes.shape) * np.tile(size, (1, 2))
                boxes = boxes + jitter
            size = boxes[:, 2:] - boxes[:, :2]
            bottom = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
            target = (points - bottom) / size
            valid = ((target >= [-0.65, -1.0]) & (target <= [0.65, 0.35])).all(axis=1)
            excluded += int((~valid).sum())
            dest = data[record["role"]]
            for values, value in zip(
                dest,
                [
                    env.features(boxes)[valid],
                    target[valid],
                    np.asarray(carrier_labels)[valid],
                    size[valid],
                ],
                strict=True,
            ):
                values.append(value)
        if i % 300 == 0:
            write_json(
                out / "status.json",
                dict(phase="training base estimator", completed=i, total=len(records)),
            )
            print("BASE WORLDS", i, flush=True)
    if any(not value[0] for value in data.values()):
        raise ValueError("Calibration groups contain no eligible carrier observations")
    arrays = {key: [np.concatenate(a) for a in value] for key, value in data.items()}
    x, y, labels, size = arrays["fit"]
    if len(x) > 120000:
        selected = rng.choice(len(x), 120000, replace=False)
        x, y, labels, size = [a[selected] for a in (x, y, labels, size)]
    estimator = BaseEstimator.fit(x, y, labels)
    estimator.save(out / "base-estimator.json")
    xval, yval, lval, sval = arrays["calibration_holdout"]
    predicted = estimator.offsets(xval, lval)
    before = np.linalg.norm(yval * sval, axis=1)
    after = np.linalg.norm((predicted - yval) * sval, axis=1)
    validation = dict(
        fit_samples=len(x),
        calibration_samples=len(xval),
        excluded_extreme_or_outside_box_targets=excluded,
        median_pixels_before=float(np.median(before)),
        median_pixels_after=float(np.median(after)),
        p95_pixels_before=float(np.quantile(before, 0.95)),
        p95_pixels_after=float(np.quantile(after, 0.95)),
        note=(
            "Disjoint original TRAIN worlds. Visible GT boxes, not detector boxes; "
            "performance can degrade on detector errors, occlusions and new camera perspectives."
        ),
    )
    write_json(out / "base-validation.json", validation)
    np.savez_compressed(
        out / "base-calibration-samples.npz", x=xval, y=yval, labels=lval, sizes=sval
    )
    print("BASE VALIDATION", json.dumps(validation), flush=True)
    # Archive only camera/zone calibration from each evaluation clip. The engine
    write_json(out / "status.json", dict(phase="complete", fit_samples=len(x)))
    return validation
