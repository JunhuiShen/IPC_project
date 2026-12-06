#!/usr/bin/env python3
"""Generate a second suite with separated swept projections."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
from pathlib import Path
from random import Random

from generate_benchmark import GROUPS, add, cross, direction, dot, pair, reference, scale

SEED_START = 50000
GAPS = (1e-6, 1e-3, 0.02, 0.2)


def maximum_projection(q, axis):
    moving = (q["point_or_edge"], q["triangle_or_edge"])[q["moving"]]
    if q["motion"]=="translation":
        return max(dot(axis,p) for p in moving)+max(0,dot(axis,q["displacement"]))
    q0, *vector = q["quaternion"]
    norm=math.hypot(*vector)
    spin=scale(vector,1/norm)
    angle=2*math.atan2(norm,q0)
    maxima=[]
    for p in moving:
        axial=dot(p,spin)*dot(spin,axis)
        a=dot(p,axis)-axial
        b=dot(cross(spin,p),axis)
        upper=max(a,a*math.cos(angle)+b*math.sin(angle))
        if math.atan2(b,a) % (2*math.pi) <= angle:
            upper=math.hypot(a,b)
        maxima.append(axial+upper)
    return max(maxima)


def shard(item):
    root,group,first,last=item
    target=root/"labels"/f"{group}-{first:05d}.jsonl.gz"
    with gzip.open(target,"wt",compresslevel=3) as stream:
        for index in range(first,last):
            base_index=index+SEED_START
            for attempt in range(101):
                seeds=pair(group,base_index,attempt)
                if seeds is not None:
                    break
            else:
                raise RuntimeError(f"No valid base pair for control {group}/{index}")
            q=seeds[0]
            normal=direction(Random(f"clearance:{base_index}:{group}"))
            fixed = ("triangle_or_edge","point_or_edge")[q["moving"]]
            gap=GAPS[index%len(GAPS)]
            upper=maximum_projection(q,normal)
            lower=min(dot(normal,p) for p in q[fixed])
            shift=scale(normal,upper-lower+gap*q["scale"])
            q[fixed]=[add(p,shift) for p in q[fixed]]
            hit,initial,toi=reference(q)
            if hit or initial:
                raise RuntimeError(f"Separated projections disagree with exact reference for {q['id']}")
            q.update(id=f"{group}/{index:05d}:control", source=f"{group}/{index:05d}",
                     protocol="separated-projection", reference_hit=False, reference_toi=None,
                     initially_touching=False, perturbation=gap)
            stream.write(json.dumps(q,separators=(",",":"),allow_nan=False)+"\n")
    n=last-first
    return f"{group}/{first}", dict(file=f"labels/{target.name}", labeled_queries=n,
                                   counts=dict(queries=n,reference_hits=0,reference_misses=n),
                                   sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("root",type=Path)
    args.add_argument("--queries-per-group",type=int,default=10000)
    args.add_argument("--workers",type=int,default=8)
    a=args.parse_args()
    root=a.root.resolve()
    (root/"labels").mkdir(parents=True)
    tasks=[(root,g,i,min(a.queries_per_group,i+1000)) for g in GROUPS
           for i in range(0,a.queries_per_group,1000)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        shards=dict(pool.map(shard,tasks,chunksize=1))
    manifest=dict(status="complete", style="separated projections", first_seed_index=SEED_START,
                  queries_per_group=a.queries_per_group, relative_gaps=GAPS, shards=shards)
    content=json.dumps(manifest,indent=2,sort_keys=True)+"\n"
    (root/"manifest.json").write_text(content)
    print("Frozen control manifest SHA256:",hashlib.sha256(content.encode()).hexdigest(),flush=True)


if __name__=="__main__":
    main()
