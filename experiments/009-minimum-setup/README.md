# Minimum setup: draw image zones once

The recommended workflow uses a fixed source, the existing browser zone editor,
and a locally saved image-zone YAML file. No Unity camera matrices, survey,
AprilTags, camera height, per-pallet dimensions or additional trained component
are required. Camera calibration is deleted from the runtime, not an optional path.
YOLO still supplies detections and class predictions; this experiment freezes them.

The regular `pv-demo` CLI saves and reloads local zones without PostgreSQL. Its
portable YAML includes camera ID, image dimensions, zone polygons and version.
Version snapshots preserve earlier geometry for event-log review. One process
owns one local zone file; database-backed shared storage remains an explicit option.

## Reproduce

See [the complete workflow](../../docs/warehouse-workflow.md) for starting the
browser, drawing three zones and sharing the saved file across commands.

```sh
uv run pv-warehouse replay --tracks /data/tracks.jsonl --video /data/clip.mp4 \
  --zones /data/camera-zones.yaml --out /data/new-replay
uv run pv-warehouse compare --manifest /data/image-zone-manifest.json \
  --out /data/new-comparison
```

A manifest clip supplies `name`, `tracks`, `video`, `zones` and `truth`; `zones`
is the only geometry source. Legacy `calibration` inputs are rejected. Comparison defaults to the current fast policy, records the input mode
and hashes, and loads annotations only after logging. No automatic threshold
selection or metric-file construction is needed for the image-zone run.

## Evidence and limitations

The current image-only fast mode was measured on the same ten 120-second,
15-FPS reviewed synthetic clips and frozen predictions used in study 008:

| Input mode | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| **Image zones only, two-pixel margin** | **1370** | **128** | **4** | **91.46%** | **99.71%** |
| Historical metric mapping (removed), 0.20 m margin | 1370 | 138 | 4 | 90.85% | 99.71% |

The image path and archived metric run miss exactly the same annotated zone events. The image mode captures 686/689
entries and 684/685 exits, with 79 false entry records and 49 false exits. It gives
10 fewer false logs / 0.61 percentage points higher precision on this suite.
These configurations also differ in margin/speed units; this is a comparison of
current versus archived configurations, not an isolated estimate of calibration's effect.

The image polygons are precisely defined synthetic floor outlines, standing in
for accurate manual marking. No camera matrices or measured floor coordinates
enter the image-mode logger. Ground-truth event labels are used for scoring only.
The first second is excluded symmetrically, IDs are ignored, matching is one-to-one
by direction/type/zone/time within two seconds, and all extra records/cutoff misses
remain counted. Clips have been reviewed repeatedly; they are not an untouched
holdout or measured HMGMA deployment. Human drawing errors, camera movement,
real lens distortion and real-site transfer remain unvalidated. Precision is not
99%, and event recall is not overall pipeline accuracy.

Changing pose, crop or resolution requires checking/redrawing the saved zones.
The pixel path does not promise metre-based distances or physical margins. No
marker detector, automatic camera-drift monitor, TensorRT or Jetson benchmark is
claimed by this change.

The packaged `compare` command processed all 18,000 frames. A separate canonical
`replay --zones` of clip 06 processed 1,800 frames and produced exactly the same
events as comparison. Input and implementation fingerprints were verified.
[Machine-readable results](results.json) retain per-clip scores, missed truth
indices, configuration, fingerprints and report checksums. Local engine timing
excludes shared video decoding and classical flow; it is not a deployment benchmark.

## Calibration removal

The camera-matrix/survey module, DLT solver, calibration CLI, runtime flags and
metric branch are deleted. `ImageGeometry` retains only frame dimensions and
pixel polygons; `PassageConfig.boundary_margin_pixels` now describes the actual
two-pixel default directly. Audit coordinates are named `image_point` instead of
`floor_point`. Canonical production event/database records are unchanged.
The removal check compares every event against the prior image-only run, allowing
only that coordinate-field rename. It also checks the exact same missed truth
indices and canonical replay parity; see `results.json` for current fingerprints.
