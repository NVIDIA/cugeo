# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authored near-incidence inputs and an independent high-precision topology model.

The model evaluates Cartesian great-circle definitions on exact binary64 input
angles, with 120-digit Decimal arithmetic and 200 Taylor terms. Every nonzero
sign must exceed 1e-95; ambiguous model signs fail generation. The subnormal
equatorial gap instead uses exact ordered longitude intervals.
"""

from decimal import Decimal, localcontext
from functools import cache
import math
from random import Random


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit(a):
    n = math.sqrt(dot(a, a))
    return tuple(x/n for x in a)


def vector(p):
    lon, lat = map(math.radians, p)
    return math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)


def coordinates(p):
    return [math.degrees(math.atan2(p[1], p[0])),
            math.degrees(math.atan2(p[2], math.hypot(p[0], p[1])))]


def identity_cases():
    out = []
    for name, left, right in [
        ("pole-range-arcs", [[10, 70], [10, 75]], [[10, 80], [10, 90]]),
        ("pole-range-point", [[10, 70]], [[10, 80], [10, 90]]),
        ("south-pole-range-arcs", [[10, -70], [10, -75]], [[10, -80], [10, -90]]),
        ("transpolar-first-bound", [[13, 70]], [[13, 80], [-167, 80]]),
        ("transpolar-second-bound", [[-167, 75]], [[13, 80], [-167, 80]]),
        ("south-transpolar-first-bound", [[13, -70]], [[13, -80], [-167, -80]]),
        ("south-transpolar-second-bound", [[-167, -75]], [[13, -80], [-167, -80]]),
        ("transpolar-opposite-pole", [[0, -90]], [[13, 80], [-167, 80]]),
        ("south-transpolar-opposite-pole", [[0, 90]], [[13, -80], [-167, -80]]),
        ("symmetric-long-span", [[0, 0]], [[160, -10], [-160, 10]]),
        ("symmetric-midpoint-ulp", [[math.nextafter(.5, 0), 0]], [[-19.5, -10], [20.5, 10]]),
    ]:
        out.append({"id": name, "left": left, "right": right,
                    "expectation": "model-identity-distance",
                    "allow_unresolved": name == "symmetric-midpoint-ulp"})
    return out


def identity_angle(case):
    """120-digit minimum from independent Cartesian projection or disjoint meridian intervals."""
    with localcontext() as ctx:
        ctx.prec = 120
        left, right = case["left"], case["right"]
        if len(left) == 1 and all(p[0] == left[0][0] for p in left+right):
            q = Decimal(left[0][1])
            ends = [Decimal(p[1]) for p in right]
            if not (max(ends)-min(ends) < 180 and (q < min(ends) or q > max(ends))):
                raise ValueError("independent meridian Point exclusion proof failed")
            return float(min(abs(q-p) for p in ends)*pi()/180)
        if len(left) == 2:
            if not (all(p[0] == left[0][0] for p in left+right) and
                    (max(p[1] for p in left) < min(p[1] for p in right) or
                     max(p[1] for p in right) < min(p[1] for p in left))):
                raise ValueError("independent disjoint meridian interval proof failed")
            gap = min(abs(Decimal(a[1])-Decimal(b[1])) for a in left for b in right)
            return float(gap*pi()/180)

        def angle(y, x):
            ratio = y/abs(x)
            scale = 1
            while ratio >= Decimal("0.1"):
                ratio /= 1+(1+ratio*ratio).sqrt()
                scale *= 2
            term = total = ratio
            for k in range(1, 200):
                term *= -ratio*ratio
                total += term/(2*k+1)
            result = scale*total
            return result if x > 0 else pi()-result

        p, a, b = [precise_vector(*q) for q in left+right]
        n = cross(a, b)
        foot = cross(n, cross(p, n))
        u, v = dot(cross(a, foot), n), dot(cross(foot, b), n)
        floor = Decimal("1e-95")
        if u < -floor or v < -floor:
            result = min(angle(dot(cross(p, q), cross(p, q)).sqrt(), dot(p, q)) for q in (a, b))
        elif u > floor and v > floor and abs(dot(p, n)) > floor:
            result = angle(abs(dot(p, n)), dot(cross(p, n), cross(p, n)).sqrt())
        else:
            raise ValueError("independent identity projection sign unresolved")
        if result <= floor:
            raise ValueError("identity negative control is not proven disjoint")
        return float(result)


def cases():
    out = []

    def add(name, left, right, uncertain=False):
        out.append({"id": name, "left": left, "right": right,
                    "expectation": "model-topology", "allow_unresolved": uncertain})

    rng = Random(3209045)
    for meters in (5.56, 2.22, 1.11, .111, .011, .0011):
        width = meters/6371008.7714/2
        for direction in (10, 30, 90):
            for trial in range(60):
                center = vector((rng.uniform(-180, 180), rng.uniform(-89, 89)))
                other = center if trial % 12 else tuple(-x for x in center)
                angle = rng.random()*2*math.pi

                def arc(p, theta):
                    axis = (0, 0, 1) if abs(p[2]) < .97 else (0, 1, 0)
                    east = unit(cross(axis, p))
                    north = cross(p, east)
                    tangent = tuple(x*math.cos(theta)+y*math.sin(theta) for x, y in zip(east, north))
                    return [coordinates(tuple(x*math.cos(t)+y*math.sin(t) for x, y in zip(p, tangent)))
                            for t in (-width, width)]

                add(f"short-cross-{meters}-{direction}-{trial:02}", arc(center, angle),
                    arc(other, angle+math.radians(direction)))
    add("short-long-crossing",
        [[-58.718578879744484, -33.98226678471706], [-174.54617599347657, -16.19083451891474]],
        [[-167.47869691403446, -21.68163991057347], [-167.47869691303447, -21.68163990857347]])

    rng = Random(11)
    for i in range(80):
        ends = [[rng.uniform(-180, 180), rng.uniform(-70, 70)] for _ in range(2)]
        a, b = map(vector, ends)
        weight = rng.uniform(.1, .9)
        middle = unit(tuple((1-weight)*x+weight*y for x, y in zip(a, b)))
        p = coordinates(middle)
        normal = unit(cross(a, b))
        far = coordinates(tuple(x*math.cos(.1)+y*math.sin(.1) for x, y in zip(middle, normal)))
        for ulps in range(-3, 4):
            q = p.copy()
            for _ in range(abs(ulps)):
                q[1] = math.nextafter(q[1], -math.inf if ulps < 0 else math.inf)
            add(f"guard-point-{i:02}-{ulps}", [q], ends, True)
            add(f"guard-junction-{i:02}-{ulps}", ends, [q, far], True)
        for exponent in range(-15, -8):
            width = math.radians(10.0**exponent)
            short = [coordinates(tuple(x*math.cos(t)+y*math.sin(t) for x, y in zip(middle, normal)))
                     for t in (-width, width)]
            if short[0] != short[1]:
                add(f"guard-straddle-{i:02}-{exponent}", ends, short, True)
    add("guard-subnormal-equator-gap", [[-20, 0], [0, 0]], [[1e-300, 0], [20, 0]], True)
    for i, (a, b, c, h, d, y) in enumerate([
        (97.36379537529493, 113.35241980215248, 97.363795375295, -1e-20, 122.38975094056009, 4.205100611949735),
        (-140.90883264738537, -117.51407184354447, -140.90883264738505, -1e-20, -103.91201109520107, .0005293285066219765),
        (-97.8651212350701, -75.31742678589237, -97.86512123507003, -1e-15, -94.07649713188944, 1.1692661036859702),
        (-149.70398684122773, -137.76797380760593, -149.70398684122748, -1e-20, -121.34308170671396, .007068988151454598),
    ]):
        add(f"guard-endpoint-crossing-{i}", [[a, 0], [b, 0]], [[c, h], [d, y]], True)
    # These inputs share the exact (0,0) interior by central symmetry.
    for angle in (1e-6, 1e-8, 1e-10):
        add(f"near-parallel-cross-{angle}", [[-20, -10], [20, 10]],
            [[-20, -10-angle], [20, 10+angle]])
    return out


@cache
def pi():
    with localcontext() as ctx:
        ctx.prec = 130

        def atan_inverse(n):
            x = Decimal(1)/n
            term, total = x, x
            for k in range(1, 200):
                term *= -x*x
                total += term/(2*k+1)
            return total

        return 16*atan_inverse(5)-4*atan_inverse(239)


@cache
def precise_vector(lon, lat):
    def trig(degrees):
        x = Decimal(float(degrees))*pi()/180
        s, c, ts, tc = x, Decimal(1), x, Decimal(1)
        for k in range(1, 200):
            ts *= -x*x/((2*k)*(2*k+1))
            tc *= -x*x/((2*k-1)*(2*k))
            s += ts
            c += tc
        return s, c

    sl, cl = trig(lon)
    sp, cp = trig(lat)
    return cp*cl, cp*sl, sp


def topology(case):
    if case["id"] == "guard-subnormal-equator-gap":
        a, b = case["left"], case["right"]
        if not (all(p[1] == 0 for p in a+b) and a[0][0] < a[1][0] < b[0][0] < b[1][0]):
            raise ValueError("equatorial gap proof failed")
        return "disjoint"
    with localcontext() as ctx:
        ctx.prec = 120

        def sign(x):
            if abs(x) < Decimal("1e-95"):
                raise ValueError(f"unresolved independent model sign: {case['id']}")
            return 1 if x > 0 else -1

        left, right = case["left"], case["right"]
        if len(left) == 1:
            p, a, b = [precise_vector(*p) for p in left+right]
            sign(dot(p, cross(a, b)))
            return "disjoint"
        if left[0] == right[0] or left[0] == right[1] or left[1] == right[0] or left[1] == right[1]:
            return "intersects"
        a, b, c, d = [precise_vector(*p) for p in left+right]
        n, m = cross(a, b), cross(c, d)
        q = cross(n, m)
        signs = [sign(dot(cross(a, q), n)), sign(dot(cross(q, b), n)),
                 sign(dot(cross(c, q), m)), sign(dot(cross(q, d), m))]
        return "intersects" if all(s == signs[0] for s in signs) else "disjoint"
