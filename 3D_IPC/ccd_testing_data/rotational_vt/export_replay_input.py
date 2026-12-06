#!/usr/bin/env python3
"""Stream a CCD dataset into the replay driver's input format."""

import argparse
import gzip
import json
from pathlib import Path
import sys
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", type=Path, help="Dataset directory, original tar archive, or a JSONL gzip file")
args = parser.parse_args()


def emit(stream):
    for line in stream:
        q = json.loads(line)
        assert q["kind"] in ("fv", "ee") and q["motion"] in ("rotation", "translation")
        vertices = q["point_or_edge"] + q["triangle_or_edge"]
        points = [component for vertex in vertices for component in vertex]
        fields = (q["id"], q["kind"], q["motion"], q["moving"], *points,
                  *q["displacement"], *q["quaternion"])
        print(" ".join(map(str, fields)))


try:
    if args.dataset.is_dir():
        manifest = json.loads((args.dataset / "manifest.json").read_text())
        for entry in manifest["shards"].values():
            if "file" in entry:
                with gzip.open(args.dataset / entry["file"], "rt") as stream:
                    emit(stream)
    elif args.dataset.suffix == ".tar":
        with tarfile.open(args.dataset, mode="r|") as archive:
            for item in archive:
                if item.isfile() and item.name.startswith("labels/") and item.name.endswith(".jsonl.gz"):
                    with gzip.GzipFile(fileobj=archive.extractfile(item), mode="rb") as stream:
                        emit(stream)
    else:
        with gzip.open(args.dataset, "rt") as stream:
            emit(stream)
except BrokenPipeError:
    sys.stdout = open("/dev/null", "w")
