# Warehouse fast movement events

Three-class synthetic detector and frozen-video movement-log evidence. The model
and data stay outside Git; the model card records checksums and the fixed recipe.

See [the reproducible workflow](../../docs/warehouse-workflow.md) for commands,
package responsibilities, scoring rules and limitations. This is a separate
three-class synthetic study from the single-class LOCO/SORDI model; its scores
must not be compared as if they used the same dataset or target classes.

The original learned-offset comparison is historical evidence, not a supported
production dependency. The offset regressor and its fitting/loading interfaces
were removed in favour of conventional positioning. See
[the deterministic follow-up](../008-deterministic-events/README.md) for the
replacement experiments and deployment limits. The frozen detector is unchanged.
