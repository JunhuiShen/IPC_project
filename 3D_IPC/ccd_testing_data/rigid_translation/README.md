# Rigid translation CCD

These 21,539 initially disjoint queries isolate a translation of one rigid
body against a fixed body. They were derived from the one-moving-body CCD
query captures made with Rigid IPC v1.0.0, commit
`d839af457236e7363b14c2e482a01d8160fa447e`.
[Rigid IPC release](https://github.com/ipc-sim/rigid-ipc/releases/tag/v1.0.0)

| Translating primitive | Queries | Reference hits | Reference misses | Our FP | Our FN | Rigid IPC FP | Rigid IPC FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vertex | 1,155 | 216 | 939 | 0 | 0 | 60 | 0 |
| Triangle | 2,064 | 68 | 1,996 | 0 | 0 | 247 | 0 |
| Segment | 18,320 | 892 | 17,428 | 0 | 0 | 998 | 0 |

The `labels/` directory contains the start geometry, displacement of
the moving primitive, exact reference labels, and the two CCD outcomes.
The `moving` field identifies the translating side. The displacement
applies to every vertex of that primitive. The `source` field identifies
the capture shard and query index. Reported impact times come from the
detectors.

The [CCD replay exporter](../rotational_vt/export_replay_input.py) and
[drivers](../rotational_vt/replay) support this dataset directory and its
individual shards. The source credit and license are shared with the
[rotational segment–segment data](../rotational_ee/README.md).
