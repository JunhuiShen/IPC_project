# Fixed-axis rotational vertex–triangle CCD dataset

The dataset contains **12,318,885** distinct, initially disjoint
queries and **23,629** exact contact cases.

| Motion | Queries | Reference hits | Reference misses |
| --- | ---: | ---: | ---: |
| Rotating vertex vs fixed triangle | 6,060,169 | 15,687 | 6,044,482 |
| Rotating triangle vs fixed vertex | 6,258,716 | 7,942 | 6,250,774 |

## Capture and normalization

The source is the [Rigid IPC v1.0.0 release](https://github.com/ipc-sim/rigid-ipc/releases/tag/v1.0.0)
at commit `d839af457236e7363b14c2e482a01d8160fa447e`. The capture executable records vertex–triangle
pairs and both endpoint poses during the released scenes.

The scenes come from Ferguson et al., *Intersection-free Rigid Body
Dynamics*, ACM Transactions on Graphics, 2021. The Rigid IPC project
credits the bolt model to YSoft be3D under CC BY-SA 3.0.
[Paper, scenes, and model credits](https://ipc-sim.github.io/rigid-ipc/)

- Bolt from `04-bolt.json`. The capture recorded 75 complete simulation steps and yielded 495 labeled shards from 1,627 captures.
- Piston from `02-piston.json`. The capture recorded 260 complete simulation steps and yielded 337 labeled shards from 840 captures.
- Wrecking-ball from `08-wrecking-ball.json`. The capture recorded 100 complete simulation steps and yielded 21 labeled shards from 21 captures.

The dataset includes the first 446 processed shards and each remaining shard whose capture index is a multiple of 5. Selection uses capture order. The oracle processed 8,528,752
captured vertex–triangle records. Duplicate normalized paths share one entry.

For each recorded relative rotation, we hold the other body fixed and
express both primitives relative to the moving body's center. We derive
one fixed-axis arc from the recorded start. If the recorded translation is
nonzero, we also derive an arc at the translated center. The translation
must be clear according to the independent reference. When it encounters
contact first, the construction uses 90 percent of the reference translation
impact time and verifies that the clipped prefix is clear. The `protocol`
field distinguishes the three constructions.

## Query representation and labels

Each query includes the capture scene, shard, and source record index in
`source`. The single vertex is stored in `point_or_edge` and the three
triangle vertices in `triangle_or_edge`. `moving` is 0 for the vertex and
1 for the triangle. The geometry is at the start of the arc, with the
rotation center at the origin. The quaternion is ordered as `[w, x, y, z]`
and specifies the end rotation relative to the start. All paths use the
shortest arc with angle proportional to time.

The reference checks contact of the finite primitives at any point in the
arc using the exact rational representation of the serialized binary64
input. A half-angle parameter gives polynomial candidate equations, and
exact signs at algebraic roots test membership. The `reference_hit` field
is the Boolean label. `reference_toi` is its approximate normalized time
of first contact for a hit. Initial contact cases and exact duplicates are
recorded in the manifest.

## Files

- `labels/` contains all 853 compressed shards. Each JSONL file stores
  one query per line. The original transport archive has SHA-256
  `ef50709479ee88582a2f9f39a1459dc20a8cbe2fe542e179bc2ba4202695c6d9`.
- `positive_queries.jsonl.gz` contains the exact-contact subset.
- `coverage.csv` gives exact hits and misses by scene, moving primitive,
  and construction.
- `manifest.json` records the input and output shard mapping.
- `SHA256SUMS` verifies the query shards, positive subset, and manifest.
- `export_replay_input.py` streams this directory, an individual shard,
  or the positive subset into the CCD replay-driver input format.
- `prepare_queries.py` and `label_rotational_vt.py` implement the
  independent reference and the capture conversion. The optional GMP
  backend uses the same rational operations.

## Paired comparison

The [comparison results](comparison/README.md) cover queries for which both
detectors returned a result. The reference inputs above cover the full dataset.

The `replay/` directory contains the narrow-phase drivers. Link
`run_our_ccd.cpp` against `IPC::ipc` and `run_rigid_ipc.cpp` against the
Rigid IPC v1.0.0 `ipc::rigid` target. Both accept an input text path and a
CSV output path. For a small replay, export one compressed label shard.

```sh
python3 export_replay_input.py labels/bolt-ccd-queries-000.jsonl.gz > queries.txt
```
