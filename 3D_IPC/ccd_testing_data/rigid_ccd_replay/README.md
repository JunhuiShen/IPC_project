# Narrow-phase CCD comparison

[Table 6](paper_table_6.csv) combines the existing
[one-moving-vertex linear benchmark](../linear/README.md) with three
new fixed-axis rotation rows. The linear baseline is Tight Inclusion
v1.0.6. The rotation baseline is Rigid IPC v1.0.0, using zero minimum
separation and its default time-of-impact tolerance of 0.0001.
[Rigid IPC project](https://ipc-sim.github.io/rigid-ipc/) ·
[Tight Inclusion benchmark](https://continuous-collision-detection.github.io/tight_inclusion/)

The [rigid-motion comparison](rigid_motion_comparison.csv) also contains
the measured translations of whole primitives. A translating triangle
or segment gives every vertex or endpoint the same displacement.

## Inputs and selection

The generated benchmark contains 240,000 exact-labeled queries.
The witness suite uses 25,000 seeded geometries per motion and primitive
pair. Each geometry gives a contact witness and a perturbation, with
realized labels computed by the reference. The constructions vary
primitive size, motion magnitude, contact time, and incidence. They use
shortened motions, finite-feature boundary shifts, and plane offsets.
A pair is resampled if the exact reference finds initial intersection.

A second suite has 10,000 separated-projection controls per motion and
primitive pair, drawn from disjoint seed indices. Each suite was frozen
with a manifest hash before its replay. The exact reference classifies
the serialized inputs. [Results by suite](by_suite.csv) ·
[Results by test family and scale](per_stratum.csv)

The [scene check](scene_counts.json) uses a fixed ID hash with a target
of 100,000 start-rotation vertex–triangle queries per scene from the
existing captured inputs. It uses the native captured-angle edge–edge
rotations and the previously verified rigid translations for the other
scene-derived groups. These figures are reported separately from the
constructed results. The selection uses the scene, construction, and
query ID. [Scene datasets](../README.md)

## Replay and counting

The two narrow-phase implementations receive the same serialized
motions. Our translation calls use the fallback-disabled mode. The
replay reports exact-contact errors and records incomplete Rigid IPC
calls separately. It first used a 0.1 CPU-second budget per query and
retried unfinished queries at 2 and 10 CPU seconds. The paired CSV files
contain the 239,944 queries with both results. The 56 remaining timeouts
include 54 rotations and two translations.

`labeled_inputs.tar` contains the complete two input suites. The
`manifest.json` within each suite records the input shard hashes.
`witness_paired.csv.gz` and `clearance_paired.csv.gz` hold the matched
outputs and reported impact times. The provided generator, exact
reference, and replay scripts record the case construction and batching.

The timed Rigid IPC driver in `baseline_driver/` links to the upstream
`ipc::rigid` target. The [project driver](../rotational_vt/replay)
links to `IPC::ipc`. Both use the same serialized primitive motions.
An independent exact-reference spot check matched 144 queries
across the two generated suites and six roles.
