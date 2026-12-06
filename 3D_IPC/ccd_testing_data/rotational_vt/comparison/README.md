# Rotational vertex–triangle CCD comparison

Both CCD methods returned a result for each of the 12,318,855
queries in this comparison. The exact reference identified
23,626 contacts.

| Moving primitive | Queries | Reference hits | Reference misses | Our FP | Our FN | Rigid IPC FP | Rigid IPC FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total | 12,318,855 | 23,626 | 12,295,229 | 0 | 0 | 176,011 | 0 |
| Triangle | 6,258,714 | 7,941 | 6,250,773 | 0 | 0 | 74,413 | 0 |
| Vertex | 6,060,141 | 15,685 | 6,044,456 | 0 | 0 | 101,598 | 0 |

The [full labeled dataset](../README.md) contains 12,318,885
queries. The paired comparison excludes 30 queries
that exceeded Rigid IPC's final limit of 30 CPU seconds per query.

Our detector calls the CPU closed-form rotational vertex–triangle kernel
directly. The driver evaluates a rotating triangle through the equivalent
inverse rotation of the vertex. The comparator uses the Rigid IPC v1.0.0
piecewise-linear vertex–triangle routine with zero minimum separation
and its default time-of-impact tolerance of 0.0001.

The CSV summaries list the paired counts by moving primitive and scene.
`per_query_results.tar` contains compressed CSV shards with exact labels,
both detector outcomes, and impact times. The query ID matches the ID
in the labeled dataset.
