# Fixed-axis rotational segment–segment CCD

These queries come from one-moving-body captures made with Rigid IPC v1.0.0,
commit `d839af457236e7363b14c2e482a01d8160fa447e`.
Both edges are expressed relative to the moving body's initial center.
The first edge rotates while the second remains fixed.
[Rigid IPC release](https://github.com/ipc-sim/rigid-ipc/releases/tag/v1.0.0)

| Rotation angles | Queries | Reference hits | Reference misses | Our FP | Our FN | Rigid IPC FP | Rigid IPC FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Captured | 487,172 | 0 | 487,172 | 0 | 0 | 4,031 | 0 |
| Fourfold | 487,172 | 363 | 486,809 | 0 | 0 | 31,440 | 0 |

The fourfold version preserves each starting configuration and rotation axis
and multiplies the swept angle by four. It is a stress test of the CCD
queries. All arcs are shorter than a half-turn, and the inputs are initially
disjoint. An independent exact test used the rational half-angle equations
to label the finite-segment intersections. Each row stores the exact
contact decision and the two detectors' results. The comparison measures
contact occurrence over the step.

The gzip-compressed JSON Lines shards are in `labels/`. The quaternion
uses scalar-first order. The rotation vector stores the corresponding
axis-angle rotation. The `source` field identifies the original capture
shard and query index. Files with the same source in the two versions
share their starting geometry. Impact times are detector outputs.

The [shared replay drivers](../rotational_vt/replay) call our CPU CCD and
Rigid IPC's piecewise-linear edge–edge routine. The exporter accepts the
dataset directory and individual compressed shards. The following command
exports one fourfold shard.

```sh
python3 ../rotational_vt/export_replay_input.py labels/fourfold-002.jsonl.gz > queries.txt
```

## Credit

These test inputs are derived from the code and query captures of Zachary
Ferguson, Minchen Li, Teseo Schneider, Francisca Gil-Ureta, Timothy Langlois,
Chenfanfu Jiang, Denis Zorin, Danny M. Kaufman, and Daniele Panozzo,
*Intersection-free Rigid Body Dynamics*, ACM Transactions on Graphics, 2021.
[Paper and project](https://ipc-sim.github.io/rigid-ipc/)
