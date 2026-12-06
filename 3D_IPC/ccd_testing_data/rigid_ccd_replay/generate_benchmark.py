#!/usr/bin/env python3
"""Generate a fixed, labeled rigid CCD stress benchmark before detector replay."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
from pathlib import Path
from random import Random

from prepare_queries import reference


VERSION = 1
SEED = 202612058219
GROUPS = ("translation-vt", "translation-ee", "rotation-vt", "rotation-ee")
GAPS = (1e-12, 1e-9, 1e-6, 1e-3)


def add(a, b):
    return tuple(x+y for x,y in zip(a,b,strict=True))


def scale(a, s):
    return tuple(x*s for x in a)


def dot(a, b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def cross(a, b):
    ax,ay,az=a
    bx,by,bz=b
    return ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx


def unit(a):
    return scale(a, 1/math.hypot(*a))


def direction(rng):
    return unit(tuple(rng.gauss(0,1) for _ in range(3)))


def planar_direction(rng):
    phi = rng.uniform(0,2*math.pi)
    return math.cos(phi), math.sin(phi), 0.


def rotate(p, axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return add(add(scale(p,c), scale(cross(axis,p),s)), scale(axis,(1-c)*dot(axis,p)))


def quaternion(axis, angle):
    return (math.cos(angle/2), *scale(axis,math.sin(angle/2)))


def pair(group, index, attempt=0):
    rng = Random(f"{SEED}:{VERSION}:{group}:{index}:{attempt}")
    motion, primitive = group.split("-")
    rotation = motion == "rotation"
    edge = primitive == "ee"
    planar = index % 32 == 0
    grazing = index % 4 in (0,1) and not planar
    side = (index//128) % 2
    role = "triangle" if not edge and side else "vertex" if not edge else "edge"
    length = (0.01,1.,100.)[(index//8) % 3]
    gap_index = (index//32) % len(GAPS)
    offset = GAPS[gap_index]
    time = rng.uniform(.06,.94)
    axis = (0.,0.,1.) if planar else direction(rng)
    angle = rng.lognormvariate(-1.6,1.0)
    angle = min(1.4,max(.002,angle)) * rng.choice((-1,1))
    heading = planar_direction(rng) if planar else direction(rng)
    displacement = scale(heading, length*rng.uniform(.1,3.))

    if rotation:
        radial = unit(cross(axis, direction(rng)))
        first = add(scale(radial, length*rng.uniform(.15,3.)),
                    scale(axis,0. if planar else length*rng.uniform(-1,1)))
    else:
        first = scale(planar_direction(rng) if planar else direction(rng),length*rng.uniform(.2,2.))

    def at(p, t):
        return rotate(p,axis,angle*t) if rotation else add(p,scale(displacement,t))

    moving = [first]
    anchor_start = first
    if edge:
        along = planar_direction(rng) if planar else direction(rng)
        segment = scale(along, length*rng.uniform(.3,2.))
        moving.append(add(first,segment))
        anchor_start = add(first,scale(segment,rng.uniform(.02,.98)))
    anchor = at(anchor_start,time)
    tangent = unit(scale(cross(axis,anchor),angle)) if rotation else heading

    if edge:
        if planar:
            static_dir = planar_direction(rng)
        else:
            moving_dir = unit(add(at(moving[1],time),scale(at(moving[0],time),-1)))
            static_dir = unit(add(moving_dir,scale(direction(rng),rng.uniform(.001,.06)))) if grazing else direction(rng)
        vector = scale(static_dir,length*rng.uniform(.3,2.))
        weight = rng.uniform(.05,.95)
        fixed = [add(anchor,scale(vector,-weight)),add(anchor,scale(vector,1-weight))]
        outside = [add(anchor,scale(vector,offset)),add(anchor,scale(vector,1+offset))]
    else:
        if planar:
            normal = axis
        elif grazing:
            perpendicular = unit(cross(tangent,direction(rng)))
            normal = unit(add(perpendicular,scale(tangent,rng.uniform(.001,.06))))
        else:
            normal = direction(rng)
        tangent0 = unit(cross(normal,direction(rng)))
        tangent1 = cross(normal,tangent0)
        e0 = scale(tangent0,length*rng.uniform(.3,2.))
        e1 = scale(tangent1,length*rng.uniform(.1,2.))
        w0,w1 = (1e-5,.35) if index % 3 == 0 else (.25,.33)
        base = add(anchor, add(scale(e0,-w0),scale(e1,-w1)))
        fixed = [base, add(base,e0), add(base,e1)]
        base = add(anchor, add(scale(e0,offset),scale(e1,-w1)))
        outside = [base, add(base,e0), add(base,e1)]

    def make(variant, fixed_geometry, span, construction):
        first,second = moving,fixed_geometry
        if edge and side:
            first,second=second,first
        sign=-1 if not edge and side else 1
        q = quaternion(axis, sign*span*angle) if rotation else (1.,0.,0.,0.)
        d = (0.,0.,0.) if rotation else scale(displacement,sign*span)
        identifier=f"{group}/{index:05d}:{variant}"
        return dict(
            id=identifier, source=f"{group}/{index:05d}", protocol=construction, role=role,
            kind=primitive.replace("vt","fv"), motion=motion, moving=side,
            point_or_edge=first, triangle_or_edge=second, displacement=d, quaternion=q,
            geometry_family="coplanar" if planar else "grazing" if grazing else "general",
            scale=length, perturbation=offset if variant=="miss" else None,
        )

    witness = make("witness",fixed,1.,"contact-witness")
    if planar:
        displaced = [(x,y,z+length*offset) for x,y,z in fixed]
        miss = make("miss",displaced,1.,"plane-separation")
    elif index % 2:
        miss = make("miss",outside,1.,"outside-finite-primitive")
    else:
        miss = make("miss",fixed,max(.5*time,time-offset),"shortened-motion")

    result = []
    for q in (witness,miss):
        hit,initial,toi=reference(q)
        if initial:
            return None
        q.update(reference_hit=hit, reference_toi=toi, initially_touching=False)
        result.append(q)
    return result


def shard(item):
    root, group, first, last = item
    name=f"{group}-{first:05d}.jsonl.gz"
    path=root/"labels"/name
    counts=Counter()
    invalid_starts=0
    with gzip.open(path,"wt",compresslevel=3) as stream:
        for index in range(first,last):
            attempt=0
            q=pair(group,index)
            while q is None:
                invalid_starts+=1
                attempt+=1
                if attempt > 100:
                    raise RuntimeError(f"Could not generate initially disjoint pair {group}/{index}")
                q=pair(group,index,attempt)
            for case in q:
                counts["queries"]+=1
                counts["reference_hits"]+=case["reference_hit"]
                counts["reference_misses"]+=not case["reference_hit"]
                stream.write(json.dumps(case,separators=(",",":"),allow_nan=False)+"\n")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return f"{group}/{first:05d}", dict(file=f"labels/{name}", labeled_queries=2*(last-first),
                                      sha256=digest, rejected_initial_pairs=invalid_starts, counts=counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pairs-per-group",type=int,default=25000)
    parser.add_argument("--workers",type=int,default=28)
    args=parser.parse_args()
    root=args.root.resolve()
    (root/"labels").mkdir(parents=True)
    entries=[(root,group,i,min(i+1000,args.pairs_per_group)) for group in GROUPS
             for i in range(0,args.pairs_per_group,1000)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        shards=dict(pool.map(shard,entries,chunksize=1))
    totals={group:Counter() for group in GROUPS}
    for key,item in shards.items():
        totals[key.split("/")[0]].update(item["counts"])
    manifest=dict(status="complete", generator_version=VERSION, seed=SEED, pairs_per_group=args.pairs_per_group,
                  construction="Reproducible witness and perturbed pair; resample only exact initial intersections.",
                  totals=totals, shards=shards)
    serialized=json.dumps(manifest,indent=2,sort_keys=True)+"\n"
    (root/"manifest.json").write_text(serialized)
    print(json.dumps(totals,indent=2),flush=True)
    print("Frozen manifest SHA256:",hashlib.sha256(serialized.encode()).hexdigest(),flush=True)


if __name__=="__main__":
    main()
