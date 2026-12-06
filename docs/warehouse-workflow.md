# Minimum-setup warehouse detection and fast movement logging

Fast mode is the default for `pv-infer --events`, `pv-demo` and `pv-warehouse replay`.
It logs observed boundary passages, retains state through brief flicker and uses
motion evidence to suppress jitter. All geometry is in source-image pixels, with a two-pixel boundary margin. Initial occupancy, tracker disappearance,
source replacement and clip termination do not establish physical crossings.
`--event-mode confirmed` selects a longer confirmation window. Both modes use the same replacement engine; the original occupancy/retirement
engine and its legacy switch have been removed.

## Package ownership

| Package | Responsibility |
|---|---|
| `palletvision-zones` | Zone geometry, configuration, boundary distances and event/track contracts |
| `palletvision-motion` | Canonical `ZoneEngine`, motion evidence, local passage history and image geometry |
| `palletvision-infer` | Detector backends, media sampling, ByteTrack, canonical video event logs |
| `palletvision-warehouse` | Image-zone comparison, replay, scoring and review |
| `palletvision-train` | Training, checkpoint continuation, evaluation and export |

Tests and language-neutral fixtures live within their owning packages. The root
`conftest.py` only registers the packaged database fixtures. `scripts/` contains
reusable launchers and utilities; datasets, weights, videos and one-off study
outputs are ignored. The Unity generator lives in the separate private
`gt-axlab-hmgma/warehouse-scene-generator` repository.

## Recommended setup: mark three image zones once

No Unity process, floor survey, marker board, camera height or lens parameters are
required for this path. Fix the camera/view, load its real source in the existing
browser demo, draw and name the three zone polygons, and save them. The saved
configuration contains image dimensions and pixel corners, not measured floor
coordinates. The detector weights and class mapping still need to match the task.

```sh
uv sync --all-packages --frozen
uv run pv-demo --source 0 --weights /models/pallets.onnx \
  --classes pallet_type_a pallet_type_b pallet_type_c
```

Start the existing browser frontend as described in the root README. The normal
`pv-demo` CLI saves zones locally at `runs/demo/zones/cam01.yaml` by default; use
`--camera-id` for another camera or `--zones /data/my-camera.yaml` for an explicit
file. The file reloads on restart and can be reused by inference and replay.
Version snapshots are retained beside it in `<file>.versions/` for log review.
One camera process owns a local file; PostgreSQL remains available explicitly
when shared storage/concurrent writers are required. Programmatic
`Settings(zone_file=None)` callers retain explicit session-only behavior.

```sh
uv run pv-infer --source /data/clip.mp4 --weights /models/pallets.onnx \
  --zones runs/demo/zones/cam01.yaml --events /data/new-run/events.jsonl \
  --classes pallet_type_a pallet_type_b pallet_type_c --fps 15 --size 960 \
  --out /data/new-run/annotated.mp4
```

Saved `--zones` files are the only geometry input. No surveyed transform,
camera matrices or physical floor mapping is accepted. The canonical fast engine
uses the bottom-middle image reference and a two-pixel boundary margin; it does
not reconstruct hidden physical contact points. Changing camera pose, crop or
resolution requires checking/redrawing zones. There is no automatic camera-drift
monitor. The detector's class mapping still must match the configured classes.

On ten reviewed synthetic clips with precise image polygons, this mode captured
1,370/1,374 zone events (99.71% recall), with 128 false records (91.46% precision).
The removed metric implementation is retained only as archived study 008 evidence.
Human drawing error, lens distortion and real-factory transfer remain unvalidated.
See study 009 for the current image-zone protocol and verification.

Local training checkpoints require the training package, installed by the workspace
command above. For a standalone installation use `palletvision-infer[checkpoints]`.
Load only trusted local `.pt` checkpoints. ONNX models remain supported. No fitted
offset model, per-class geometry or estimator checkpoint is loaded after YOLO.

Video inference writes canonical event records plus a neighbouring
`events.tracks.jsonl` audit trace containing source frame indices, video times,
tracks and relative movement times. Canonical record timestamps identify when
records were produced; use trace times to align recorded video events. The trace
retains unresolved cutoff history; it does not manufacture end-of-video exits.

## Replay, evaluate and inspect

```sh
scripts/warehouse.command replay --tracks /data/frozen-tracks.jsonl \
  --video /data/clean.mp4 --zones runs/demo/zones/cam01.yaml \
  --out /data/replay --detach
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

The historical learned-offset result is preserved in the experiment record only.
Production interfaces no longer accept `--base-estimator` or `fit-base`; those
commands/options are removed rather than maintained as a parallel logger.
Detector weights and the 25k/20-epoch training recipe have not changed.

The deterministic comparison and selected policy are recorded in
`experiments/008-deterministic-events/`; the minimum-setup follow-up is study 009. These ten clips have been repeatedly
reviewed during development. They are not an untouched test or measured HMGMA
transfer. Every emitted unmatched record is a false positive; unmatched truth at
clip termination remains a miss. Event recall is not detector mAP or overall accuracy.

## Compare frozen detections without another model

```sh
uv run pv-warehouse compare --manifest /data/comparison-manifest.json \
  --variants /data/declared-variants.json --out /data/new-comparison
```

The manifest is `{"clips": [{"name": "clip_01", "tracks": "tracks.jsonl",
"video": "clip.mp4", "zones": "zones.yaml", "truth": "truth.json"}]}`.
Each clip supplies its saved `zones` file. Legacy `calibration` entries are rejected.
Paths are absolute or relative to that manifest. Truth is a relative-time event
list, loaded **after** all variants finish the clip. The variants JSON maps simple
names to `PassageConfig` options (for example `observations` and
`boundary_margin_pixels`). The default is one current `fast` variant. Pass an explicit variants JSON for
engineering comparisons; all distances to zone edges remain pixels. The plan
records exact options, input mode and hashes
before scoring; the command never selects thresholds or promotes a policy.

Each frame is decoded once and its classical optical flow is shared between
variants. Only current frame/track state and the small emitted event lists are
retained. `results.json` separates engine time from shared decoding/flow work;
`plan.json` fingerprints inputs and implementation files. Input changes invalidate
the run. Per-clip outputs retain emitted movements, matches, false positives,
misses and unresolved cutoff counts. No neural model, regressors, appearance
embeddings or pallet ground-truth labels are used by post-processing.

## Engine replacement and caller migration

The original `palletvision_zones.engine` module has been removed. Runtime callers
use `palletvision_motion.engine.ZoneEngine`; neutral `Track` and `Transition`
contracts live in `palletvision_zones.types`. The demo, ordinary video inference
and frozen-track replay all instantiate that one engine. Geometry and
configuration remain in the lightweight zones package. Motion-history and pixel
components are internal implementation helpers, not parallel runtime engines.

`ZoneEngine.update(tracks, seconds, image)` accepts typed track observations;
`update_rows(rows, seconds, image)` accepts saved detector/tracker records through
the same path. Supply image-zone polygons, `(width, height)`, source-video
timestamps, optional frame pixels and the model class mapping. Missing
tracks are observed as an empty batch; there is no retirement-generated-exit API.
`reset()` and `set_zones()` clear evidence without emitting movement records.

The old `--hysteresis`, `--event-mode legacy`, `--calibration` and
`calibrate-camera` interfaces have been removed. There is no calibration fallback. Select
`fast` (default) or `confirmed` to choose confirmation settings within the same
implementation. Existing event JSON, database versioning and zone polygons remain
compatible; code importing the old engine must migrate explicitly. Audit event
coordinates use `image_point` in pixels; the misleading `floor_point` field is removed.
`ZoneEngine.from_geometry` accepts only `ImageGeometry`, which contains dimensions
and pixel polygons. The old Environment, matrix/survey helpers and environment
arguments are deleted.

Language-neutral replacement fixtures in
`packages/palletvision-motion/tests/golden/` cover a strip transfer with an ID reset,
stationary flicker, boundary jitter and multiple moving pallet types. Their expected
passages are derived from the declared physical paths, with IDs ignored. Legacy
fixtures that required first-sighting entries or disappearance exits are removed.
