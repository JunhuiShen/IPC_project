"""Retry queries that exceeded the first Rigid IPC replay budget."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
from pathlib import Path

from replay_shards import COUNTS, compare, read_queries

def collect_unresolved(item):
    summary, results = item
    with gzip.open(results, "rt", newline="") as stream:
        ids = {row["id"] for row in csv.DictReader(stream) if row["rigid_ipc_status"] == "timeout"}
    expected = sum(group["rigid_ipc_timeouts"] for group in summary["groups"])
    assert len(ids) == expected
    queries = [query for query in read_queries(Path(summary["source"])) if query["id"] in ids]
    assert len(queries) == expected
    return queries

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("ours", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--workers", type=int, default=56)
    parser.add_argument("--cpu-us", type=int, default=2000000)
    parser.add_argument("--long-tail", action="store_true")
    args = parser.parse_args()

    full = args.root / ("replay-retry" if args.long_tail else "replay-full")
    snapshot = json.loads((full / "run_complete.json").read_text())
    assert snapshot.get("failed", []) == []
    sources = []
    for file in sorted(full.glob("*.json")):
        if file.name == "run_complete.json":
            continue
        record = json.loads(file.read_text())
        if any(group["rigid_ipc_timeouts"] for group in record["groups"]):
            sources.append((record, file.with_suffix(".csv.gz")))

    destination = args.root / ("replay-final-retry" if args.long_tail else "replay-retry")
    destination.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        queries = sorted((query for rows in pool.map(collect_unresolved, sources, chunksize=2)
                          for query in rows), key=lambda query: query["id"])
        assert len(queries) == snapshot["totals"]["rigid_ipc_timeouts"]
        assert len({q["id"] for q in queries}) == len(queries)
        print(f"Retrying {len(queries):,} queries at {args.cpu_us / 1000000:g} CPU seconds per query.",
              flush=True)
        inputs = destination / "queries.jsonl.gz"
        with gzip.open(inputs, "wt", compresslevel=3) as stream:
            for query in queries:
                stream.write(json.dumps(query, separators=(",", ":")) + "\n")
        batch_size = 1 if args.long_tail else 8
        futures = [
            pool.submit(compare, (f"retry-{offset:06d}", inputs, queries[offset:offset+batch_size],
                                  destination, args.ours, args.baseline, args.cpu_us))
            for offset in range(0, len(queries), batch_size)
        ]
        totals = Counter()
        for done, future in enumerate(as_completed(futures), 1):
            for row in future.result()["groups"]:
                totals.update({column: row[column] for column in COUNTS})
            if done % 25 == 0 or done == len(futures):
                print(f"Retried {totals['queries']:,}/{len(queries):,}, "
                      f"{totals['rigid_ipc_timeouts']:,} still timed out", flush=True)
    assert totals["queries"] == len(queries)
    finished = dict(totals=totals, cpu_budget_us=args.cpu_us, shards=len(futures))
    temporary = destination / "run_complete.json.tmp"
    temporary.write_text(json.dumps(finished, indent=2) + "\n")
    temporary.replace(destination / "run_complete.json")
    print(json.dumps(finished, indent=2))

if __name__ == "__main__":
    main()
