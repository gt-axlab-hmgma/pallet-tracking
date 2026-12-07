# Archived deterministic floor-mapping experiment

This is historical engineering evidence. The surveyed/matrix camera calibration
implementation and its runtime/CLI interfaces have been deleted from the proposed
stack. This record does not describe an available deployment option. The supported
image-zone workflow and current verification are in [study 009](../009-minimum-setup/README.md).
The 25k/20-epoch detector and saved detections are unchanged from study 007.

## Protocol

All ten 120-second, 15-FPS clips are previously reviewed synthetic development
clips. No claim of an untouched test or Hyundai-site transfer is made. Matching
is one-to-one by direction, zone, type and source-video time within two seconds;
tracker IDs are ignored. Startup at/before one second is excluded on both sides.
Every unmatched emitted record counts against precision; cutoff misses and
unresolved histories are retained. Geometry still uses the original centre-based
zone truth, rather than changing the definition to improve the score.

The initial predeclared screen on clips 6 and 7 compared box-bottom positioning,
0.15/0.20-metre margins, fixed 5%/10% upward box insets, 90% flow weighting,
floor-midpoint projection and a second observation. It did not fit coefficients.
The inset/flow alternatives did not justify replacing the simple bottom reference.
The second observation reduced false events but missed an additional final-frame
entry in clip 7; it cannot be selected only on its precision improvement.

Full-clip comparisons declare observation counts and physical margins before
scoring. A separate declared dual-clearance candidate asks for two observations
beyond a shallow boundary band, or one observation beyond twice that clearance.
It has no special cutoff rule: deeper observed crossings can resolve immediately
at any point in a clip. None of these alternatives changes detector predictions.

The original comparison fingerprinted inputs/implementation, shared video/flow
and scored labels after replay. Original artifacts remain in ignored
`data/experiments/deterministic-calibration/`; the current command accepts only
image-zone manifests and cannot reproduce these deleted metric variants.

## Historical metric result (implementation removed)

The historical metric configuration used one observation, no added confirmation or
class-settling delay, and a 0.20-metre boundary margin. The simpler 0.20 m
rule and the dual-clearance 0.10/0.20 m rule produced identical aggregate scores;
the simpler rule was selected for that experiment. Neither metric rule is shipped. The study settings were explicit engineering
choices on reviewed development clips, not learned class-conditioned coefficients.

| Method | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Historical learned offset, 0.10 m fast | 1370 | 129 | 4 | 91.39% | 99.71% |
| Fixed bottom, 0.10 m fast | 1370 | 152 | 4 | 90.01% | 99.71% |
| **Selected fixed bottom, 0.20 m fast** | **1370** | **138** | **4** | **90.85%** | **99.71%** |
| Fixed bottom, 0.30 m fast | 1369 | 127 | 5 | 91.51% | 99.64% |
| Two observations, 0.10 m | 1368 | 91 | 6 | 93.76% | 99.56% |
| Three observations, 0.10 m | 1366 | 57 | 8 | 95.99% | 99.42% |

The selected rule removes 14/152 (9.21%) false logs versus the non-learned control
without losing a captured event in aggregate or either direction. It captures
686/689 entries and 684/685 exits. Its precision is 0.55 percentage points below
the historical learned offset. It has not achieved 99% precision or perfect recall.
The near-boundary normal-motion checks screened on clips 6/7 reduced false logs
but added a miss; they were not promoted. See `results.json` for all recorded
variants, screening scope, report hashes and timing limits.

## Historical calibration and timing scope

The deleted implementation cached matrix/floor mappings and could derive a
homography from surveyed static landmarks. Independent survey checks and a
lens-undistorted coordinate system were required. Those requirements are not part
of current setup because that implementation is removed. Original survey and
runtime measurements below remain historical results only.

## References

- Criminisi, Reid and Zisserman, [Single View Metrology](https://www.microsoft.com/en-us/research/publication/single-view-metrology-4/): plane geometry and measurement uncertainty.
- Kalal, Mikolajczyk and Matas, [Forward-Backward Error](https://cmp.felk.cvut.cz/~matas/papers/kalal-2010-fb_track-icpr.pdf): rejecting inconsistent image-point trajectories. This check already exists in the optical-flow component.
- Hirschmüller, [Stereo Processing by Semi-Global Matching](https://elib.dlr.de/55367/): a conventional depth alternative requiring additional calibrated views; not used in this monocular implementation.

A static-landmark sensitivity study covered all ten camera geometries, using
independent zone-centre checks. With ideal landmarks, four well-spread points
and all available zone-corner points both recovered the mapping to numerical
precision. With simulated 1-pixel landmark noise over 50 trials per camera, the
worst-camera 95th-percentile error was about 0.76 m with four landmarks versus
0.34 m with all available landmarks. This is a hypothetical perturbation, not
measured deployment accuracy. The sensitivity results helped characterize the
removed approach and do not validate any real-site installation.

Local Apple M5 Pro timings for complete fixed-reference positioning plus cached
floor mapping were about 0.023 ms for 30 boxes and 0.025 ms for 100 boxes. These
synthetic-input microbenchmarks exclude detector, tracker, optical flow and event
logic. Caching the floor mapping reduced its isolated 30-point cost from about
0.019 to 0.012 ms in the same benchmark. No target-device speedup is inferred.


The sole supported operator workflow is the image-zone path in study 009.
