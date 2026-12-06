#!/usr/bin/env python3
"""Stream exactly labeled single-moving-vertex queries from a Tight Inclusion archive."""

import argparse
from collections import Counter
import csv
from itertools import combinations, islice
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rotational_vt"))
from prepare_queries import F, Motion, cross, dot, point_triangle_events, sub


def volume(a, b, c):
    return dot(a, cross(b, c))


def on_swept_corner(point, triangle, end):
    """The swept triangle is the convex hull of the four corner positions."""
    start, a, b = triangle
    u, v, w, p = (sub(vertex, start) for vertex in (end, a, b, point))
    determinant = volume(u, v, w)
    if determinant == 0:
        stationary = Motion("translation")
        return any(point_triangle_events(stationary, point, face)
                   for face in combinations((*triangle, end), 3))
    weights = (volume(p, v, w), volume(u, p, w), volume(u, v, p))
    return all(weight * determinant >= 0 for weight in (*weights, determinant - sum(weights)))


def reference(kind, start, end, moving):
    if kind == "edge-edge":
        fixed = 2 if moving < 2 else 0
        a, b = start[fixed:fixed+2]
        swept = (start[moving], end, start[moving ^ 1])
        return bool(point_triangle_events(Motion("translation", sub(b, a)), a, swept))
    if moving == 0:
        return bool(point_triangle_events(
            Motion("translation", sub(end, start[0])), start[0], start[1:],
        ))
    triangle = (start[moving], *(start[i] for i in range(1, 4) if i != moving))
    return on_swept_corner(start[0], triangle, end)


def source_records(archive):
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            name = Path(member.name)
            if not member.isfile() or name.suffix != ".csv" or name.parent.name not in ("edge-edge", "vertex-face"):
                continue
            with source.extractfile(member) as stream:
                rows = csv.reader(line.decode("ascii") for line in stream)
                for index, first in enumerate(rows):
                    record = [first, *islice(rows, 7)]
                    if len(record) != 8 or any(len(line) != 7 for line in record):
                        raise ValueError(f"Malformed query {member.name}:{index}")
                    label = int(first[6])
                    if label not in (0, 1) or any(int(line[6]) != label for line in record):
                        raise ValueError(f"Inconsistent reference label {member.name}:{index}")
                    coordinates = [
                        tuple(F(int(line[i]), int(line[i+1])) for i in range(0, 6, 2))
                        for line in record
                    ]
                    yield name.parent.name, f"{archive.name}/{member.name}:{index}", coordinates, bool(label)


def exact_point(point):
    return [str(coordinate) for coordinate in point]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--counts-only", action="store_true")
    args = parser.parse_args()
    counts = {name: Counter(queries=0, reference_hits=0, reference_misses=0)
              for name in ("point", "triangle_vertex", "edge_endpoint")}
    originals = already_one = 0
    for archive in args.archives:
        for kind, identifier, coordinates, source_hit in source_records(archive):
            originals += 1
            start, end = coordinates[:4], coordinates[4:]
            active = [i for i in range(4) if start[i] != end[i]]
            for moving in active:
                hit = reference(kind, start, end[moving], moving)
                if len(active) == 1:
                    already_one += 1
                    if hit != source_hit:
                        raise ValueError(f"Original single-moving-vertex case disagrees with the published label: {identifier}")
                role = "edge_endpoint" if kind == "edge-edge" else "point" if moving == 0 else "triangle_vertex"
                counts[role]["queries"] += 1
                counts[role]["reference_hits"] += hit
                counts[role]["reference_misses"] += not hit
                if not args.counts_only:
                    print(json.dumps(dict(
                        id=f"{identifier}:{moving}", kind=kind, moving_vertex=moving,
                        start=[exact_point(p) for p in start],
                        end=exact_point(end[moving]), reference_hit=hit,
                    ), separators=(",", ":")))
    metadata = dict(source_queries=originals, source_queries_with_one_moving_vertex=already_one, by_motion=counts)
    print(json.dumps(metadata, indent=2), file=sys.stdout if args.counts_only else sys.stderr)


if __name__ == "__main__":
    main()
