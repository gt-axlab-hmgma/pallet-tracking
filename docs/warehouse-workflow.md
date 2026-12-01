# Warehouse detection and fast movement logging

Fast mode is the default for `pv-infer --events`, `pv-demo` and `pv-warehouse replay`.
It logs observed boundary passages, retains state through brief flicker and uses
motion evidence to suppress jitter. Initial occupancy, tracker disappearance,
source replacement and clip termination do not establish physical crossings.
`--event-mode confirmed` selects a longer confirmation window. Both modes use the same replacement engine; the original occupancy/retirement
engine and its legacy switch have been removed.

## Package ownership

| Package | Responsibility |
|---|---|
| `palletvision-zones` | Zone geometry, configuration, boundary distances and event/track contracts |
| `palletvision-motion` | Canonical `ZoneEngine`, motion evidence, local passage history and calibration |
| `palletvision-infer` | Detector backends, media sampling, ByteTrack, canonical video event logs |
| `palletvision-warehouse` | Train-only base fitting, frozen-track replay, scoring and review |
| `palletvision-train` | Training, checkpoint continuation, evaluation and export |

Tests and language-neutral fixtures live within their owning packages. The root
`conftest.py` only registers the packaged database fixtures. `scripts/` contains
reusable launchers and utilities; datasets, weights, videos and one-off study
outputs are ignored. The Unity generator lives in the separate private
`gt-axlab-hmgma/warehouse-scene-generator` repository.

## Reproduce a calibrated run

Run from this repository. Supply explicit artifact paths; no sibling checkout or
experiment identifier is embedded in the tools.

```sh
uv sync --all-packages
uv run pv-warehouse fit-base --manifest /data/dataset/manifest.json --out /data/base-fit
uv run pv-infer --source /data/clip.mp4 --weights /data/best.pt \
  --events /data/new-run/events.jsonl --calibration /data/camera.json \
  --base-estimator /data/base-fit/base-estimator.json \
  --classes pallet_type_a pallet_type_b pallet_type_c --fps 15 --size 960 --conf 0.05 \
  --out /data/new-run/annotated.mp4
```

Local training checkpoints require the training package, installed by the workspace
command above. For a standalone installation use `palletvision-infer[checkpoints]`.
Load only trusted local `.pt` checkpoints. ONNX models remain supported.

A camera environment JSON has `width`, `height`, `camera` and `zones`, matching
`palletvision_motion.calibration.Environment`. Camera matrices and floor zone
polygons are calibration inputs; no carrier positions, identities or future
movements are provided to inference. `Environment.from_frame` can extract that
calibration from a Unity metadata frame. Fit-base reads the original dataset
manifest and metadata, selects 1,800 fit worlds plus 300 disjoint calibration
holdout worlds from its **train** split, and records provenance hashes. Change
those counts with `--fit-worlds` and `--holdout-worlds`.

With image-space zones alone, use `--zones /data/zones.yaml` and omit the metric
calibration and estimator. The image dimensions must match the video. This
uncalibrated box-bottom fallback is useful for ordinary cameras; the measured
learned-base results below apply to metric calibration, not this fallback.
In the demo, declare the model's class mapping with `--classes`; its single-class
default remains `pallet_unknown`. Redraw zones after changing camera dimensions.

Video inference writes canonical event records plus a neighbouring
`events.tracks.jsonl` audit trace containing source frame indices, video times,
tracks and relative movement times. Canonical record timestamps identify when
records were produced; use trace times to align recorded video events. The trace
retains unresolved cutoff history; it does not manufacture end-of-video exits.

## Replay, evaluate and inspect

```sh
scripts/warehouse.command replay --tracks /data/frozen-tracks.jsonl \
  --video /data/clean.mp4 --calibration /data/camera.json \
  --base-estimator /data/base-fit/base-estimator.json --out /data/replay --detach
scripts/warehouse.command score --truth /data/ground-truth.json \
  --events /data/replay/events.jsonl --out /data/scores.json
scripts/warehouse.command review /data/replay
scripts/warehouse.command serve /data/replay --port 8090
```

Replay accepts frozen frame records containing `frame_index`, `time_seconds` and
`tracks` (`track_id`, `class_id`, `xyxy`). It verifies frame continuity and video
alignment. Replay's default class names are A/B/C, while canonical inference uses
`pallet_type_a/b/c`; normalize the annotation's type names before comparing them.
Scoring consumes relative-time event dictionaries (`time_seconds`, `event_type`,
`zone_id`, `object_type`); `pv-infer` exposes these in each trace frame's `events`.
Tracker IDs are ignored. Matching is one-to-one by type, zone, direction and time
within two seconds. All unmatched predictions count; the first second is excluded
symmetrically. Cutoff misses remain in the score.

Detached replay survives a terminal/chat ending and writes its own status and log.
It does not restart a failed process automatically. Inspect the status before
consuming outputs. A successful replay can be scored independently; truth labels
are never an input to the movement engine.

## Frozen 25k/20-epoch evidence

The three-class synthetic detector used 25,000 train, 4,167 validation and 4,167
test images, each with an independent world/camera arrangement, at input size 960.
The training budget was 20 total epochs (batch 8, 62,500 steps), continuing the
four-epoch checkpoint with optimizer and EMA history intact. Validation mAP50–95
was 86.42%; synthetic image-test mAP50–95 was 86.28%. The detector was frozen during
movement-log experiments. Its artifact hashes and recipe are recorded in
`experiments/007-warehouse-fast-events/model-card.json`.

| Logging on ten reviewed 120-second synthetic clips | True events | False events | Misses | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Original logs | 1,370 | 2,878 | 4 | 32.25% | 99.71% |
| Fast (default) | 1,370 | 129 | 4 | 91.39% | 99.71% |
| Longer confirmation | 1,366 | 79 | 8 | 94.53% | 99.42% |

The package reproduced the frozen fast events frame-for-frame across 18,000 frames;
the packaged fitting workflow reproduced the original estimator parameters exactly.
Fast mode is the chosen recall-focused default. It has **not** reached 99% precision
or perfect movement capture. Aggregate recall also hides entry/exit differences:
fast captured 686/689 entries and 684/685 exits. Two of its four misses occur at
119.933 seconds; they remain counted. The other misses involve a class/initial
occupancy ambiguity and an occluded entry.

These clips have been reviewed repeatedly during development. They are development
evidence, not an untouched test or measured HMGMA transfer. A diagnostic on matched,
correct-type detector boxes improved median floor-point error from 6.60 to 4.91
pixels but worsened the 95th percentile from 22.72 to 33.76 pixels. Unmatched and
wrong-type detections were excluded from that diagnostic, but remain represented
in the event scores. New real recordings and new held-out synthetic worlds are
needed before claiming operational accuracy.

## Engine replacement and caller migration

The original `palletvision_zones.engine` module has been removed. Runtime callers
use `palletvision_motion.engine.ZoneEngine`; neutral `Track` and `Transition`
contracts live in `palletvision_zones.types`. The demo, ordinary video inference
and frozen-track replay all instantiate that one engine. Geometry and
configuration remain in the lightweight zones package. Motion-history and pixel
components are internal implementation helpers, not parallel runtime engines.

`ZoneEngine.update(tracks, seconds, image)` accepts typed track observations;
`update_rows(rows, seconds, image)` accepts saved detector/tracker records through
the same path. Use source-video timestamps and optional frame pixels. For calibrated
cameras, `ZoneEngine.from_environment` retains the exact supplied floor geometry.
Image-zone callers also supply `(width, height)` and their class mapping. Missing
tracks are observed as an empty batch; there is no retirement-generated-exit API.
`reset()` and `set_zones()` clear evidence without emitting movement records.

The old `--hysteresis` and `--event-mode legacy` flags have been removed. Select
`fast` (default) or `confirmed` to choose confirmation settings within the same
implementation. Existing event JSON, database versioning and zone polygons remain
compatible; code importing the old engine must migrate explicitly.

Language-neutral replacement fixtures in
`packages/palletvision-motion/tests/golden/` cover a strip transfer with an ID reset,
stationary flicker, boundary jitter and multiple moving pallet types. Their expected
passages are derived from the declared physical paths, with IDs ignored. Legacy
fixtures that required first-sighting entries or disappearance exits are removed.
