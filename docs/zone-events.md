# Zone boundaries and event contracts

`palletvision_zones` owns polygon validation, image-coordinate zone configuration,
boundary distances and the shared `Track`/`Transition` types. These helpers do
not emit movement events. The movement engine uses them to evaluate crossings.

Tests live beside their owning packages. Boundary-distance checks cover inside,
edge and outside points, including nearest-corner distances and reversed winding.

The supported event engine is `palletvision_motion.engine.ZoneEngine`, shared by
live tracking, video inference and replay. The original occupancy engine is removed;
there is no legacy runtime selection. Fast and confirmed are settings of the same
replacement. See [the warehouse workflow](warehouse-workflow.md) for migration,
saved image zones, event semantics and evaluation limits.
