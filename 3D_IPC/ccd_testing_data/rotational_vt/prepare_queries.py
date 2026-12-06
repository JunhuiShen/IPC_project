#!/usr/bin/env python3
"""Normalize Rigid IPC fixtures and label single-motion CCD with exact predicates."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
import os
from pathlib import Path

F = Fraction
if os.environ.get("IPC_REFERENCE_GMP") == "1":
    from gmpy2 import mpq as F


ZERO = (F(0),)
ONE = (F(1),)
ORIGIN = (0.0, 0.0, 0.0)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def scale(a, value):
    return tuple(value * x for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return tuple(a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1)))


def trim(poly):
    end = len(poly)
    while end > 1 and poly[end - 1] == 0:
        end -= 1
    return tuple(poly[:end])


def plus(a, b):
    result = [F(0)] * max(len(a), len(b))
    for i, x in enumerate(a):
        result[i] += x
    for i, x in enumerate(b):
        result[i] += x
    return trim(result)


def neg(a):
    return tuple(-v for v in a)


def minus(a, b):
    return plus(a, neg(b))


def mul(a, b):
    result = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] += x * y
    return trim(result)


def scaled_poly(a, x):
    return trim(tuple(v * x for v in a))


def vminus(a, b):
    return tuple(minus(x, y) for x, y in zip(a, b))


def dot_poly(a, b):
    p, q, r = (mul(x, y) for x, y in zip(a, b))
    return plus(plus(p, q), r)


def cross_poly(a, b):
    return tuple(minus(mul(a[i], b[j]), mul(a[j], b[i])) for i, j in ((1, 2), (2, 0), (0, 1)))


class Algebraic:
    """A rational number or an expression a + b sqrt(d) over the rationals."""

    def __init__(self, a, b=F(0), d=F(0)):
        self.a, self.b, self.d = F(a), F(b), F(d)

    def sign(self, poly):
        a = b = F(0)
        for c in reversed(poly):
            a, b = a * self.a + b * self.b * self.d + c, a * self.b + b * self.a
        if b == 0 or self.d == 0:
            return (a > 0) - (a < 0)
        if a == 0:
            return (b > 0) - (b < 0)
        if (a > 0) == (b > 0):
            return 1 if a > 0 else -1
        diff = a * a - b * b * self.d
        if diff == 0:
            return 0
        return 1 if (diff > 0) == (a > 0) else -1

    def value(self):
        with localcontext() as ctx:
            ctx.prec = 95
            def convert(x):
                return Decimal(int(x.numerator)) / Decimal(int(x.denominator))
            return float(convert(self.a) + convert(self.b) * convert(self.d).sqrt())


ENDPOINTS = [Algebraic(0), Algebraic(1)]


def roots(poly):
    poly = trim(poly)
    if len(poly) == 1:
        return []
    if len(poly) == 2:
        c, b = poly
        return [Algebraic(-c / b)]
    assert len(poly) == 3, poly
    c, b, a = poly
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    if disc == 0:
        return [Algebraic(-b / (2 * a))]
    dnum, dden = math.isqrt(disc.numerator), math.isqrt(disc.denominator)
    if dnum ** 2 == disc.numerator and dden ** 2 == disc.denominator:
        sqrt = F(dnum, dden)
        return [Algebraic((-b - sqrt) / (2 * a)), Algebraic((-b + sqrt) / (2 * a))]
    return [Algebraic(-b / (2 * a), F(sign, 1) / (2 * a), disc) for sign in (-1, 1)]


def vpoly(values, denominator=ONE):
    return tuple(scaled_poly(denominator, v) for v in values)


def in_step(value):
    return value.sign((F(0), F(1))) >= 0 and value.sign((F(1), F(-1))) >= 0


class Motion:
    def __init__(self, kind, delta=ORIGIN, quaternion=None):
        self.kind = kind
        if kind == "rotation":
            assert quaternion is not None and quaternion[0] > 0
            self.w = tuple(F(x) / F(quaternion[0]) for x in quaternion[1:])
            self.w2 = dot(self.w, self.w)
            self.denominator = (F(1), F(0), self.w2)
        else:
            self.delta = tuple(map(F, delta))
            self.denominator = ONE

    def inverse(self):
        if self.kind == "rotation":
            return Motion("rotation", quaternion=(F(1), *scale(self.w, -1)))
        return Motion("translation", delta=scale(self.delta, -1))

    def point(self, p):
        if self.kind == "translation":
            return tuple(trim((a, b)) for a, b in zip(p, self.delta))
        return self.vector(p)

    def vector(self, p):
        if self.kind == "translation":
            return vpoly(p)
        linear = scale(cross(self.w, p), 2)
        square = sub(scale(self.w, 2 * dot(self.w, p)), scale(p, self.w2))
        return tuple(trim((a, b, c)) for a, b, c in zip(p, linear, square))

    def toi(self, x):
        if self.kind == "translation":
            return x
        factor = math.sqrt(float(Fraction(int(self.w2.numerator), int(self.w2.denominator))))
        return math.atan(x * factor) / math.atan(factor)


def point_segment_events(motion, point, segment):
    a, b = segment
    d = sub(b, a)
    offset = vminus(motion.point(point), vpoly(a, motion.denominator))
    if dot(d, d) == 0:
        conditions = offset
        polynomial = next((p for p in conditions if p != ZERO), None)
        candidates = roots(polynomial) if polynomial is not None else ENDPOINTS
        return [z for z in candidates if in_step(z) and all(z.sign(p) == 0 for p in conditions)]

    conditions = cross_poly(offset, vpoly(d))
    projection = dot_poly(offset, vpoly(d))
    remaining = minus(scaled_poly(motion.denominator, dot(d, d)), projection)
    polynomial = next((p for p in conditions if p != ZERO), None)
    # In persistent collinearity, the projection reaches an endpoint or
    # is already inside the segment at the beginning of the step.
    candidates = roots(polynomial) if polynomial is not None else (
        ENDPOINTS + roots(projection) + roots(remaining)
    )
    return [z for z in candidates if in_step(z) and all(z.sign(p) == 0 for p in conditions)
            and z.sign(projection) >= 0 and z.sign(remaining) >= 0]


def point_triangle_events(motion, point, face):
    a, b, c = face
    normal = cross(sub(b, a), sub(c, a))
    if dot(normal, normal) == 0:
        longest = max(((a, b), (b, c), (c, a)), key=lambda s: dot(sub(*s), sub(*s)))
        return point_segment_events(motion, point, longest)
    point_num = motion.point(point)
    offset = vminus(point_num, vpoly(a, motion.denominator))
    coplanarity = dot_poly(offset, vpoly(normal))
    if coplanarity != ZERO:
        candidates = [z for z in roots(coplanarity) if in_step(z)]
        if not candidates:
            return []
    constraints = []
    for start, end in ((a, b), (b, c), (c, a)):
        offset = vminus(point_num, vpoly(start, motion.denominator))
        constraints.append(dot_poly(cross_poly(vpoly(sub(end, start)), offset), vpoly(normal)))
    if coplanarity == ZERO:
        candidates = ENDPOINTS + [z for p in constraints for z in roots(p) if in_step(z)]
    return [z for z in candidates if all(z.sign(p) >= 0 for p in constraints)]



def edge_edge_events(motion, moving, stationary):
    a, a1 = moving
    b, b1 = stationary
    d, e = sub(a1, a), sub(b1, b)
    if dot(d, d) == 0:
        return point_segment_events(motion, a, stationary)
    if dot(e, e) == 0:
        return point_segment_events(motion.inverse(), b, moving)

    dn = vpoly(e)
    first = motion.point(a)
    offset = vminus(vpoly(b, motion.denominator), first)
    direction = motion.vector(d)
    normal = cross_poly(direction, dn)
    if motion.kind == "rotation":
        # Closed coplanarity polynomial of the moving supporting line.
        # z is a half-angle parameter, not time.
        volume = minus(dot_poly(motion.vector(cross(a, d)), dn),
                       dot_poly(direction, vpoly(cross(e, b))))
    else:
        volume = dot_poly(offset, normal)

    if volume == ZERO:
        # Within an always-coplanar family, the first meeting occurs at
        # the beginning of the step or at an endpoint-to-segment event.
        candidates = ENDPOINTS.copy()
        for point in moving:
            candidates.extend(point_segment_events(motion, point, stationary))
        inverse = motion.inverse()
        for point in stationary:
            candidates.extend(point_segment_events(inverse, point, moving))
    else:
        candidates = roots(volume)

    normal_sq = dot_poly(normal, normal)
    move_num = dot_poly(cross_poly(offset, dn), normal)
    move_rest = minus(normal_sq, move_num)
    fixed_num = dot_poly(cross_poly(offset, direction), normal)
    fixed_rest = minus(mul(motion.denominator, normal_sq), fixed_num)
    parallel_gap = cross_poly(offset, dn)
    projection_a = neg(dot_poly(offset, dn))
    projection_a1 = plus(projection_a, dot_poly(direction, dn))
    extent = scaled_poly(motion.denominator, dot(e, e))

    def intersects(z):
        if not in_step(z):
            return False
        if z.sign(normal_sq) > 0:
            return all(z.sign(p) >= 0 for p in (move_num, move_rest, fixed_num, fixed_rest))
        if any(z.sign(p) != 0 for p in parallel_gap):
            return False
        return (
            (z.sign(projection_a) >= 0 or z.sign(projection_a1) >= 0)
            and (z.sign(minus(extent, projection_a)) >= 0
                 or z.sign(minus(extent, projection_a1)) >= 0)
        )

    return [z for z in candidates if intersects(z)]


def reference(query):
    a = [tuple(map(F, point)) for point in query["point_or_edge"]]
    b = [tuple(map(F, point)) for point in query["triangle_or_edge"]]
    motion = Motion(query["motion"], query["displacement"], query["quaternion"])
    m = query["moving"]
    if query["kind"] == "ee":
        events = edge_edge_events(motion, a if m == 0 else b, b if m == 0 else a)
    else:
        relative = motion if m == 0 else motion.inverse()
        events = point_triangle_events(relative, a[0], b)
    has_initial = any(event.sign((F(0), F(1))) == 0 for event in events)
    toi = motion.toi(min(event.value() for event in events)) if events else None
    return bool(events), has_initial, toi


def from_rotation_vector(r):
    angle = math.hypot(*r)
    if angle == 0:
        return (1.0, 0.0, 0.0, 0.0)
    return (math.cos(angle / 2), *scale(r, math.sin(angle / 2) / angle))


def quaternion_product(a, b):
    x, y = a[1:], b[1:]
    return (a[0] * b[0] - dot(x, y), *add(add(scale(x, b[0]), scale(y, a[0])), cross(x, y)))


def rotate(q, p):
    vector = q[1:]
    twice = scale(cross(vector, p), 2.0)
    return add(p, add(scale(twice, q[0]), cross(vector, twice)))


def fixture_queries(fixture, name):
    kind = fixture["type"]
    assert kind in ("ee", "fv"), (name, kind)
    body_keys = ("edge0", "edge1") if kind == "ee" else ("vertex", "face")
    fields = (("vertex0", "vertex1"), ("vertex0", "vertex1")) if kind == "ee" else (
        ("vertex",), ("vertex0", "vertex1", "vertex2"),
    )
    poses = [(fixture[key]["pose_t0"], fixture[key]["pose_t1"]) for key in body_keys]
    orientations = [from_rotation_vector(start["rotation"]) for start, end in poses]
    rotated = [[rotate(q, fixture[key][field]) for field in local_fields]
               for key, local_fields, q in zip(body_keys, fields, orientations)]
    for moving, ((start, end), q0) in enumerate(zip(poses, orientations)):
        position = start["position"]
        vertices = [[add(point, sub(start_pose["position"], position)) for point in points]
                    for (start_pose, _), points in zip(poses, rotated)]
        delta = sub(end["position"], position)
        variants = []
        if delta != ORIGIN:
            variants.append(("translation", delta, None))
        if end["rotation"] != start["rotation"]:
            q1 = from_rotation_vector(end["rotation"])
            q = quaternion_product(q1, (q0[0], *scale(q0[1:], -1)))
            if q[0] < 0:
                q = scale(q, -1)
            assert q[0] > 0, (name, q)
            if any(q[1:]):
                variants.append(("rotation", ORIGIN, q))
        for motion, displacement, q in variants:
            yield dict(id=f"{name}:{motion}:{moving}", source=name, kind=kind,
                       motion=motion, moving=moving, point_or_edge=vertices[0],
                       triangle_or_edge=vertices[1], displacement=displacement, quaternion=q)


def check_oracle():
    case = dict(motion="rotation", displacement=ORIGIN, quaternion=(1, 0, 0, 1), moving=0)
    point = [(1, 0, 0)]
    triangle = [(-2, 0.5, -2), (2, 0.5, -2), (0, 0.5, 2)]
    hit, initial, toi = reference(dict(case, kind="fv", point_or_edge=point, triangle_or_edge=triangle))
    assert hit and not initial and abs(toi - 1 / 3) < 1e-14
    far = [(a, 2, c) for a, b, c in triangle]
    assert not reference(dict(case, kind="fv", point_or_edge=point, triangle_or_edge=far))[0]
    edge = [(1, 0, -1), (1, 0, 1)]
    other = [(-1, 0.5, 0), (2, 0.5, 0)]
    hit, initial, toi = reference(dict(case, kind="ee", point_or_edge=edge, triangle_or_edge=other))
    assert hit and not initial and abs(toi - 1 / 3) < 1e-14
    planar = [(0.5, 0, 0), (1.5, 0, 0)]
    other = [(0, 0.75, 0), (1, 0.75, 0)]
    assert reference(dict(case, kind="ee", point_or_edge=planar, triangle_or_edge=other))[0]
    assert reference(dict(case, kind="ee", point_or_edge=planar,
                          triangle_or_edge=[(0, 3, 0), (1, 3, 0)]))[0] is False
    inverse = dict(case, motion="translation", displacement=(0, -1, 0), quaternion=None, moving=1)
    hit, initial, toi = reference(dict(inverse, kind="fv", point_or_edge=point, triangle_or_edge=triangle))
    assert hit and not initial and toi == 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check_oracle()
    queries = []
    summary = Counter()
    for scene, count in (("wrecking-ball", 385), ("kinematic", 13)):
        for i in range(count):
            file = args.fixtures / scene / f"ccd-test-{i:03d}.json"
            data = json.loads(file.read_text())
            for query in fixture_queries(data, f"{scene}/{file.name}"):
                hit, initial, toi = reference(query)
                summary[query["motion"], query["kind"], query["moving"],
                        "initial" if initial else "hit" if hit else "clear"] += 1
                query.update(reference_hit=hit, initially_touching=initial, reference_toi=toi)
                queries.append(query)
    args.output.write_text(json.dumps(queries, separators=(",", ":")) + "\n")
    print(f"Prepared {len(queries)} one-motion queries. Exact reference self-tests passed.")
    for key, count in sorted(summary.items()):
        print(*key, count)


if __name__ == "__main__":
    main()
