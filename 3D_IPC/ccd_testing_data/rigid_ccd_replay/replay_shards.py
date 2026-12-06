"""Replay exact-labeled queries and preserve every detector outcome."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

COUNTS = (
    "queries", "reference_hits", "reference_misses", "paired_queries",
    "paired_hits", "paired_misses", "our_fp", "our_fn", "paired_our_fp",
    "paired_our_fn", "rigid_ipc_fp", "rigid_ipc_fn", "rigid_ipc_timeouts",
    "timed_out_hits", "timed_out_misses",
)

def read_queries(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]

def records(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            assert row["hit"] in ("0", "1"), row
            yield row["id"], int(row["hit"]), row["toi"]

def run_baseline(binary, source, output, offsets, identifiers, cpu_us):
    environment = dict(os.environ, IPC_REPLAY_CPU_US=str(cpu_us))
    outcomes = []
    while len(outcomes) < len(identifiers):
        start = len(outcomes)
        child = subprocess.run(
            [str(binary), str(source), str(output), str(offsets[start])],
            env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, check=False, timeout=900,
        )
        for identifier, hit, toi in records(output):
            assert identifiers[len(outcomes)] == identifier, identifier
            outcomes.append((hit, toi))
        if child.returncode == 0:
            assert len(outcomes) == len(identifiers)
        elif child.returncode == -signal.SIGVTALRM:
            assert len(outcomes) < len(identifiers)
            outcomes.append((None, ""))
        else:
            raise RuntimeError(
                f"Rigid IPC failed at row {len(outcomes)} of {source} with "
                f"return code {child.returncode}: {child.stderr.strip()}"
            )
    return outcomes

def compare(item):
    slug, source, queries, destination, ours, baseline, cpu_us = item
    summary = destination / f"{slug}.json"
    if summary.is_file():
        return json.loads(summary.read_text())
    if queries is None:
        queries = read_queries(source)
    started = time.monotonic()
    groups = defaultdict(Counter)
    records_path = destination / f"{slug}.csv.gz"
    partial = records_path.with_suffix(".gz.tmp")
    with tempfile.TemporaryDirectory(prefix="ipc-vt-replay-") as directory:
        scratch = Path(directory)
        inputs = scratch / "queries.txt"
        offset = 0
        offsets, identifiers = [], []
        with inputs.open("wb") as stream:
            for query in queries:
                identifier = query["id"]
                assert query["kind"] in ("fv", "ee") and query["motion"] in ("rotation", "translation"), identifier
                coordinates = [c for point in query["point_or_edge"] + query["triangle_or_edge"] for c in point]
                fields = (identifier, query["kind"], query["motion"], query["moving"], *coordinates,
                          *query["displacement"], *query["quaternion"])
                data = (" ".join(map(str, fields)) + "\n").encode("ascii")
                offsets.append(offset)
                identifiers.append(identifier)
                stream.write(data)
                offset += len(data)

        own_output = scratch / "our.csv"
        own = []
        if queries:
            subprocess.run([str(ours), str(inputs), str(own_output)], check=True,
                           capture_output=True, text=True, timeout=120)
            for index, (identifier, hit, toi) in enumerate(records(own_output)):
                assert identifiers[index] == identifier, identifier
                own.append((hit, toi))
            assert len(own) == len(queries)

        upstream_output = scratch / "rigid-ipc.csv"
        theirs = run_baseline(baseline, inputs, upstream_output, offsets, identifiers, cpu_us)

        with gzip.open(partial, "wt", compresslevel=3, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "reference_hit", "reference_toi", "our_hit", "our_toi",
                             "rigid_ipc_hit", "rigid_ipc_toi", "rigid_ipc_status"))
            for query, (our_hit, our_toi), (their_hit, their_toi) in zip(queries, own, theirs):
                scene = query["source"].split("/", 1)[0]
                role = query["role"]
                counts = groups[scene, role, query["protocol"]]
                label = int(query["reference_hit"])
                counts["queries"] += 1
                counts["reference_hits"] += label
                counts["reference_misses"] += 1 - label
                counts["our_fp"] += our_hit == 1 and label == 0
                counts["our_fn"] += our_hit == 0 and label == 1
                if their_hit is None:
                    counts["rigid_ipc_timeouts"] += 1
                    counts["timed_out_hits"] += label
                    counts["timed_out_misses"] += 1 - label
                else:
                    counts["paired_queries"] += 1
                    counts["paired_hits"] += label
                    counts["paired_misses"] += 1 - label
                    counts["paired_our_fp"] += our_hit == 1 and label == 0
                    counts["paired_our_fn"] += our_hit == 0 and label == 1
                    counts["rigid_ipc_fp"] += their_hit == 1 and label == 0
                    counts["rigid_ipc_fn"] += their_hit == 0 and label == 1
                writer.writerow((query["id"], label, query["reference_toi"], our_hit, our_toi,
                                 their_hit, their_toi, "timeout" if their_hit is None else "returned"))
    partial.replace(records_path)
    content = dict(
        source=str(source), budget_cpu_us=cpu_us, elapsed_seconds=time.monotonic()-started,
        groups=[dict(scene=scene, role=role, protocol=protocol,
                     **{name: counts[name] for name in COUNTS})
                for (scene, role, protocol), counts in sorted(groups.items())],
    )
    temporary = summary.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(summary)
    return content

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("ours", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--positive", action="store_true")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--cpu-us", type=int, default=100000)
    args = parser.parse_args()

    root = args.root.resolve()
    destination = root / ("replay-positive" if args.positive else "replay-full")
    destination.mkdir(exist_ok=True)
    suffix = ".jsonl.gz"
    if args.positive:
        positive = root / "delivery" / "positive_queries.jsonl.gz"
        queries = read_queries(positive)
        assert all(query["reference_hit"] for query in queries)
        sources = [(f"positive-{i:04d}", positive, queries[i:i+1000])
                   for i in range(0, len(queries), 1000)]
    else:
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["status"] == "complete"
        sources = [(p.name.removesuffix(suffix), p, None)
                   for shard in manifest["shards"].values() if "file" in shard
                   for p in [root / shard["file"]]]
    expected = len(sources)
    totals = Counter()
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(compare, (*task, destination, args.ours.resolve(),
                                            args.baseline.resolve(), args.cpu_us)): task[0]
                   for task in sources}
        for completed, future in enumerate(as_completed(futures), 1):
            slug = futures[future]
            try:
                result = future.result()
            except Exception as error:
                failed.append(slug)
                print(f"{slug}: {error}", flush=True)
                continue
            for group in result["groups"]:
                totals.update({column: group[column] for column in COUNTS})
            if args.positive or completed % 10 == 0 or completed == expected:
                print(f"{completed}/{expected} shards, {totals['queries']:,} queries, "
                      f"{totals['rigid_ipc_timeouts']:,} Rigid IPC timeouts", flush=True)
    finished = dict(totals=totals, shards=expected, failed=failed, cpu_budget_us=args.cpu_us)
    temporary = destination / "run_complete.json.tmp"
    temporary.write_text(json.dumps(finished, indent=2) + "\n")
    temporary.replace(destination / "run_complete.json")
    print(json.dumps(finished, indent=2))
    if failed:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
