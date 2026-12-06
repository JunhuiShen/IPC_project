# Linear CCD benchmark

The linear comparison uses the original rational-coordinate handcrafted
and simulation queries released by Bolun Wang, Zachary Ferguson, Teseo
Schneider, Xin Jiang, Marco Attene, and Daniele Panozzo for *A Large Scale
Benchmark and an Inclusion-Based Algorithm for Continuous Collision
Detection*, ACM Transactions on Graphics, 2021.
[Paper and project](https://continuous-collision-detection.github.io/tight_inclusion/) ·
[Handcrafted data](https://archive.nyu.edu/handle/2451/61519) ·
[Simulation data](https://archive.nyu.edu/handle/2451/61520)

Download the five original archives from the NYU pages above. The
[archive manifest](archives.json) records their source URLs, sizes,
and SHA-256 checksums.

## Single-moving-vertex queries

Each record supplies the start and end positions of the four vertices
as exact rational numbers. `derive_queries.py` creates one query per
nonzero vertex motion, holding the other three vertices at their recorded
start positions. An exact finite-primitive intersection test recomputes
the reference label for the modified trajectory. Contact at either
endpoint counts. The script checks the archived label when the source
query already has exactly one moving vertex.

A moving point sweeps a segment. A moving triangle corner sweeps the
convex hull of its endpoints and the two fixed corners. A moving edge
endpoint sweeps the triangle formed by its path and the fixed endpoint.
The reference checks intersection with the corresponding swept region.

Pass the path to a downloaded archive to the generator.

```sh
python3 derive_queries.py --counts-only /path/to/ccd-queries-handcrafted.tar.gz
```

Omit `--counts-only` to stream the adapted inputs and labels as JSON Lines.
`start` and `end` store exact rational coordinate strings, with `end`
giving the endpoint of the indexed moving vertex. The source archive,
CSV member, and row group are encoded in the query ID.

The paper's full comparison uses our CPU linear CCD and Tight Inclusion
v1.0.6 with zero minimum separation. Tight Inclusion uses its default
benchmark tolerance of 0.000001. The measured counts are in
`published_comparison.csv`.
