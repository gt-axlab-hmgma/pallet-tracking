# Zone boundaries and event contracts

`palletvision_zones` owns polygon validation, image-coordinate zone configuration,
boundary distances and the shared `Track`/`Transition` types. These helpers do
not emit movement events. The movement engine uses them to evaluate crossings.

Tests live beside their owning packages. Boundary-distance checks cover inside,
edge and outside points, including nearest-corner distances and reversed winding.
