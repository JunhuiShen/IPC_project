#!/usr/bin/env python3
"""Turn completed rigid-body CCD captures into labeled fixed-axis VT shards."""

import argparse
from collections import Counter
import gzip
from hashlib import blake2b
import json
from multiprocessing import Pool
from pathlib import Path
import struct
import time

from prepare_queries import check_oracle, fixture_queries, reference, scale, sub

PACK = struct.Struct("<B16d")


def fingerprint(query):
    points = query["point_or_edge"] + query["triangle_or_edge"]
    coords = (value for point in points for value in point)
    values = (0.0 if value == 0 else value for value in (*coords, *query["quaternion"]))
    return blake2b(PACK.pack(query["moving"], *values), digest_size=16).digest()


def label_one(item):
    source, fixture = item
    generated = list(fixture_queries(fixture, source))
    translations = {case["moving"]: case for case in generated if case["motion"] == "translation"}
    out = []
    for rotation in (case for case in generated if case["motion"] == "rotation"):
        role = rotation["moving"]
        specializations = [dict(rotation, protocol="start_rotation")]
        translation = translations.get(role)
        if translation:
            hit, initial, toi = reference(translation)
            alpha = 1.0
            protocol = "after_clear_translation"
            if hit:
                alpha = 0 if initial else 0.9 * toi
                protocol = "after_clipped_translation"
                if alpha > 0:
                    prefix = dict(translation, displacement=scale(translation["displacement"], alpha))
                    if reference(prefix)[0]:
                        alpha = 0
            if alpha > 0:
                shift = scale(translation["displacement"], alpha)
                fixed = "triangle_or_edge" if role == 0 else "point_or_edge"
                second = dict(rotation)
                second[fixed] = [sub(p, shift) for p in second[fixed]]
                second["protocol"] = protocol
                second["id"] += ":" + protocol
                specializations.append(second)
        for q in specializations:
            hit, initial, toi = reference(q)
            q.update(reference_hit=hit, initially_touching=initial, reference_toi=toi)
            out.append(q)
    return out


def counts_to_json(counts):
    return [
        dict(role=role, protocol=protocol, label=label, count=count)
        for (role, protocol, label), count in sorted(counts.items())
    ]


def publish(root, manifest):
    pending = root / "manifest.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(root / "manifest.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--scenes", nargs="+", default=["bolt", "piston", "wrecking-ball"])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--shard-stride", type=int, default=1,
                    help="Visit every Nth remaining capture shard in each scene.")
    args = ap.parse_args()
    if args.shard_stride < 1:
        ap.error("--shard-stride must be positive")
    root = args.root.resolve()
    labels = root / "labels"
    labels.mkdir(exist_ok=True)
    check_oracle()

    stage_manifest = root / "manifest.json"
    if stage_manifest.exists():
        manifest = json.loads(stage_manifest.read_text())
    else:
        manifest = {
            "status": "labeling",
            "rigid_ipc_revision": "d839af457236e7363b14c2e482a01d8160fa447e",
            "label": "Exact intersection of finite primitives during the closed fixed-axis arc.",
            "initial_state": "Initially disjoint. Exact contact at the start is excluded.",
            "protocols": {
                "start_rotation": "Prescribed relative rotation from the saved start.",
                "after_clear_translation": "Rotation about the translated center after a clear full translation.",
                "after_clipped_translation": "Rotation after a verified clear translation prefix at 90 percent of reference impact time.",
            },
            "scenes": {},
            "shards": {},
        }
    manifest["status"] = "labeling"
    if args.shard_stride > 1 and "completion_sampling" not in manifest:
        manifest["completion_sampling"] = {
            "previously_labeled_shards": len(manifest["shards"]),
            "capture_shard_stride": args.shard_stride,
            "description": "Preserve previously labeled shards and label the remaining capture at a uniform shard stride.",
        }
    publish(root, manifest)
    for name in args.scenes:
        location = root / name
        manifest["scenes"][name] = {
            "fixture": (location / "scene.txt").read_text().strip(),
            "requested_steps": int((location / "requested-steps.txt").read_text()),
        }
    seen = set()
    for entry in manifest["shards"].values():
        if "file" in entry:
            with gzip.open(root / entry["file"], "rt") as stream:
                for line in stream:
                    seen.add(fingerprint(json.loads(line)))

    with Pool(args.workers) as pool:
        while True:
            processed = False
            for name in args.scenes:
                folder = root / name
                files = sorted(folder.glob("ccd-queries-*.json"))
                done = (folder / "exit-status").is_file()
                # The writer closes each shard before creating the next.
                ready = files if done else files[:-1]
                ready = [file for file in ready
                         if int(file.stem.rsplit("-", 1)[1]) % args.shard_stride == 0]
                path = next((file for file in ready
                             if f"{name}/{file.name}" not in manifest["shards"]), None)
                if path is None:
                    continue
                processed = True
                key = f"{name}/{path.name}"
                try:
                    cases = json.loads(path.read_text())["queries"]
                except json.JSONDecodeError:
                    if not done:
                        raise
                    manifest["shards"][key] = {"error": "Incomplete final capture shard"}
                    publish(root, manifest)
                    continue
                assert all(case["type"] == "fv" for case in cases), key
                partial = labels / f"{name}-{path.stem}.jsonl.gz.tmp"
                output = labels / f"{name}-{path.stem}.jsonl.gz"
                counts = Counter()
                kept = 0
                inputs = ((f"{name}/{path.stem}:{i:05d}", q) for i, q in enumerate(cases))
                with gzip.open(partial, "wt", compresslevel=3) as stream:
                    for result in pool.imap(label_one, inputs, chunksize=48):
                        for q in result:
                            role = "vertex" if q["moving"] == 0 else "triangle"
                            tag = fingerprint(q)
                            if tag in seen:
                                counts[role, q["protocol"], "duplicate"] += 1
                                continue
                            if q["initially_touching"]:
                                counts[role, q["protocol"], "initial_contact"] += 1
                                continue
                            seen.add(tag)
                            label = "hit" if q["reference_hit"] else "clear"
                            counts[role, q["protocol"], label] += 1
                            stream.write(json.dumps(q, separators=(",", ":")) + "\n")
                            kept += 1
                partial.replace(output)
                manifest["shards"][key] = {
                    "file": str(output.relative_to(root)),
                    "source_queries": len(cases),
                    "labeled_queries": kept,
                    "counts": counts_to_json(counts),
                }
                publish(root, manifest)
                hit_count = sum(n for k, n in counts.items() if k[-1] == "hit")
                print(f"{key} -> {kept:,} labeled paths, {hit_count:,} hits", flush=True)
            if processed:
                continue
            if all((root / name / "exit-status").is_file() for name in args.scenes):
                break
            time.sleep(4)
    manifest["status"] = "complete"
    for name, scene in manifest["scenes"].items():
        scene["capture_exit_status"] = int((root / name / "exit-status").read_text())
    publish(root, manifest)
    total = sum(shard.get("labeled_queries", 0) for shard in manifest["shards"].values())
    print(f"Completed {total:,} distinct, initially disjoint queries.", flush=True)


if __name__ == "__main__":
    main()
