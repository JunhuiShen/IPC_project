# CCD accuracy near contact

The scene-derived comparison counts exact intersections as contacts. The
audit rejoined all 12,318,855 paired rotational vertex–triangle rows to
their exact labels and reran the 21,539 captured translations through
the original detectors. Both checks reproduced the published counts.

## Translations from handcrafted queries

The following replay uses the handcrafted cases of Wang et al. For
vertex–triangle queries, the point retains its recorded displacement and
the triangle stays fixed. For segment–segment queries, each distinct
nonzero endpoint displacement is applied to both endpoints of that
segment while the other segment stays fixed. Exact predicates label the
resulting binary64 inputs. The evaluation excludes three exact initial
contacts. [Source archive](https://archive.nyu.edu/handle/2451/61519)

| Primitive pair | Queries | Exact contacts | Our FP | Our FN |
| --- | ---: | ---: | ---: | ---: |
| Vertex–triangle | 12,084 | 284 | 47 | 0 |
| Segment–segment | 58,895 | 1,049 | 316 | 0 |

## Constructed tolerance cases

The [tolerance cases](tolerance_cases.jsonl.gz) have positive clearance
throughout the motion. For example, an edge rotating about the vertical
axis in a plane \(2^{-34}\) m above a fixed edge stays disjoint. The
rotational CCD reports contact at approximately 0.295 of the step
because its parallel-plane check treats that height difference as
coplanar. The larger-gap control returns a clear result. The set also
includes false positives for rotational vertex–triangle CCD and for
translation of a vertex, triangle, or segment.

Each record has an exact reference label and the measured result from
the unchanged CPU CCD kernels. The translation replays use the
fallback-disabled mode. Use the shared exporter to prepare the driver
input.

```sh
python3 rotational_vt/export_replay_input.py tolerance_cases.jsonl.gz > queries.txt
```
