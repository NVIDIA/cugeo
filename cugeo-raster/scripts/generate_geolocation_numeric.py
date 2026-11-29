#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check merge-tier arithmetic fixtures using exact stdlib Fractions.

Inputs are encoded binary64 bit patterns and integer indices. Expectations
use rational polynomial algebra and rational-to-binary64 directed conversion;
no floating expansion, production output, GDAL, or external dependency.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import random
import struct
from itertools import product

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests/data/geolocation_numeric"
REQUIRED = {"cross", "compare", "cell", "boundary", "affine", "affine_sign", "add", "sub", "mul", "div"}
TAGS = {"zero", "positive", "negative", "cancellation", "signed_zero", "extreme",
        "subnormal", "nonfinite", "signed_step", "center", "large_index"}
DISAGREEMENTS = {"cell_0", "cell_1", "cell_2", "cell_3", "boundary_0", "boundary_1",
                 "rounded_discriminant"}


def bits(value):
    return f"{struct.unpack('>Q', struct.pack('>d', value))[0]:016x}"


def directed(value, upper):
    rounded = float(value)
    exact = F(rounded)
    if (upper and exact < value) or (not upper and exact > value):
        rounded = math.nextafter(rounded, math.inf if upper else -math.inf)
    assert math.isfinite(rounded)
    assert (F(rounded) >= value) if upper else (F(rounded) <= value)
    neighbor = math.nextafter(rounded, -math.inf if upper else math.inf)
    if math.isfinite(neighbor):
        assert (F(neighbor) < value) if upper else (F(neighbor) > value)
    return bits(0.0 if rounded == 0.0 else rounded)


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def predicates(kind, values, scalar=F):
    a = list(map(scalar, values))
    p = [a[i:i+2] for i in range(0, 8, 2)]
    e = [p[0][k] - a[8+k] for k in range(2)]
    b = [p[1][k] - p[0][k] for k in range(2)]
    c = [p[2][k] - p[0][k] for k in range(2)]
    d = [(p[3][k] - p[1][k]) - (p[2][k] - p[0][k]) for k in range(2)]
    if kind == "boundary":
        u, v = a[10:]
        return [e[k] + b[k]*u + c[k]*v + (d[k]*u)*v for k in range(2)]
    qa, qb, qc = cross(b, d), cross(e, d) + cross(b, c), cross(e, c)
    return [qa, qb, qc, qb*qb - 4*qa*qc]


def image(nodes, u, v):
    weights = [(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]
    return [sum(F(p[k])*w for p, w in zip(nodes, weights)) for k in range(2)]


def exactness_cases():
    rng = random.Random(1737)
    # F=(k*(u+v),l*u*v) has a double root at query (2*k*r,l*r*r).
    for _ in range(64):
        k = 1 + rng.getrandbits(40)*2.**-40
        l = 1 + rng.getrandbits(40)*2.**-40
        r = F(rng.choice([3, 5, 7]), 8)
        nodes = [0., 0., k, 0., k, 0., 2*k, l]
        q = [2*F(k)*r, F(l)*r*r]
        assert all(F(float(x)) == x for x in q)
        assert predicates("cell", nodes + q)[3] == 0
        for direction in [-math.inf, None, math.inf]:
            y = float(q[1]) if direction is None else math.nextafter(float(q[1]), direction)
            yield "cell", nodes + [float(q[0]), y], "tangent"
    # P11=P01 implies D=-B exactly, and Q=P01 also makes the linear term zero.
    for _ in range(64):
        nodes = [[math.ldexp(rng.uniform(-2, 2), rng.randint(-30, 30)) for _ in range(2)]
                 for _ in range(3)]
        nodes.append(nodes[2][:])
        queries = [[nodes[2][0], math.nextafter(nodes[2][1], d)] for d in [-math.inf, math.inf]]
        for q in queries + [nodes[2], [0., 0.]]:
            yield "cell", [x for p in nodes for x in p] + q, "collapsed_edge"
    # Q=4*P00-3*P01 makes E=3*C; the subtraction operands have unequal scales.
    k = 5*2.**50
    for x, y in product([.5, 1.5, 2.5, 3.5], repeat=2):
        nodes = [x, y, k, -k, k, k, k/2, -k/2]
        q = [4*F(x)-3*F(k), 4*F(y)-3*F(k)]
        assert all(F(float(v)) == v for v in q)
        for direction in [-math.inf, None, math.inf]:
            yq = float(q[1]) if direction is None else math.nextafter(float(q[1]), direction)
            yield "cell", nodes + [float(q[0]), yq], "collinear_query"
    # At u=v=1/2 these four corners sum to zero independently on both axes.
    for k in [5*2.**50, 7*2.**50]:
        yield "boundary", [.5, -.5, k, -k, -k, k, -.5, .5, 0., 0., .5, .5], "cancelling_boundary"
    for _ in range(128):
        scale = 2.**rng.randint(-12, 12)
        shift = [500000.25, -7500000.]
        nodes = [[rng.randint(-64, 64)*scale + shift[k] for k in range(2)] for _ in range(4)]
        u, v = [F(rng.choice([-1, 1, 3, 5, 7]), 8) for _ in range(2)]
        q = list(map(float, image(nodes, u, v)))
        for direction in [-math.inf, None, math.inf]:
            y = q[1] if direction is None else math.nextafter(q[1], direction)
            yield "boundary", [x for p in nodes for x in p] + [q[0], y, float(u), float(v)], "translated_boundary"
    for _ in range(128):
        nodes = [[rng.uniform(-4, 4) for _ in range(2)] for _ in range(4)]
        nodes[3] = [math.nextafter(nodes[1][k]+nodes[2][k]-nodes[0][k], rng.choice([-math.inf, math.inf]))
                    for k in range(2)]
        u, v = F(3, 8), F(5, 8)
        q = list(map(float, image(nodes, u, v)))
        yield "cell", [x for p in nodes for x in p] + q, "near_affine"
        yield "boundary", [x for p in nodes for x in p] + q + [float(u), float(v)], "dyadic_boundary"


def exact(kind, values, index, center):
    a = list(map(F, values))
    if kind == "cross":
        return [cross(a[:2], a[2:])]
    if kind == "compare":
        return [a[0] - a[1]]
    if kind == "affine_sign":
        return [a[0] + a[1]*(index + F(center, 2) + a[2]) - a[3]]
    if kind in {"cell", "boundary"}:
        return predicates(kind, values)
    if kind == "affine":
        offset, step, lo, hi = a
        points = [offset + step*(index + F(center, 2) + p) for p in (lo, hi)]
    elif kind == "add":
        points = [a[0]+a[2], a[1]+a[3]]
    elif kind == "sub":
        points = [a[0]-a[3], a[1]-a[2]]
    elif kind == "mul":
        points = [x*y for x in a[:2] for y in a[2:]]
    elif kind == "div":
        points = [x/y for x in a[:2] for y in a[2:]]
    else:
        raise ValueError(kind)
    return min(points), max(points)


def generate():
    rows, kinds, tags, outcomes, signs = [], Counter(), Counter(), Counter(), Counter()
    populations, disagreements = {}, {}
    invalid, invalid_kinds, negative_division = [], Counter(), Counter()

    def disagreement(key, expected, rounded):
        sign = (expected > 0) - (expected < 0)
        if sign != (rounded > 0) - (rounded < 0):
            disagreements.setdefault(key, Counter())[str(sign)] += 1

    def add(kind, values, labels=(), index=0, center=0, failure=None):
        invalid_input = failure == "InvalidPrecondition"
        name = f"invalid_{kind}_{len(invalid)}" if invalid_input else f"{kind}_{kinds[kind]}"
        if invalid_input:
            invalid_kinds.update(labels)
        else:
            kinds[kind] += 1
            tags.update(labels)
        if failure:
            expected = failure
            if not invalid_input:
                outcomes[failure] += 1
        else:
            answer = exact(kind, values, index, center)
            outcomes["resolved"] += 1
            if kind in {"cross", "compare", "cell", "boundary", "affine_sign"}:
                result = [(x > 0) - (x < 0) for x in answer]
                signs.update(map(str, result))
                for component, sign in enumerate(result):
                    populations.setdefault(f"{kind}_{component}", Counter())[str(sign)] += 1
                if kind in {"cell", "boundary"}:
                    for i, (rational, rounded) in enumerate(zip(answer, predicates(kind, values, float))):
                        disagreement(f"{kind}_{i}", rational, rounded)
                    if kind == "cell":
                        a, b, c = map(float, answer[:3])
                        disagreement("rounded_discriminant", answer[3], b*b-4*a*c)
                expected = ",".join(map(str, result))
            else:
                expected = ",".join((directed(answer[0], False), directed(answer[1], True)))
                if kind == "div" and values[3] < 0:
                    category = "negative" if values[1] < 0 else "positive" if values[0] > 0 else "mixed"
                    negative_division[category] += 1
        (invalid if invalid_input else rows).append("\t".join((name, kind, ",".join(map(bits, values)), str(index),
                              str(center), expected, ",".join(labels) or "-")))

    up = math.nextafter(1.0, math.inf)
    down = math.nextafter(1.0, 0.0)
    for a in ([1., 1., 1., 1.], [up, 1., 1., down], [1., up, down, 1.],
              [1., -1., -1., 1.], [-0., 0., 1., 1.],
              [2.**500, 2.**-400, 2.**400, 2.**-500]):
        add("cross", a, ["cancellation", "signed_zero", "extreme"])
    for values in ([1., up], [up, 1.], [-0., 0.], [-3., 2.], [2.**900, 2.**899]):
        add("compare", values, ["positive", "negative", "zero"])

    rng = random.Random(728193)
    for _ in range(100):
        values = [math.ldexp(rng.randint(-32, 32), rng.randint(-8, 8)) for _ in range(10)]
        add("cell", values)
        add("boundary", values + [rng.choice([-.5, 0., .5, 1., 1.5]), rng.choice([0., .5, 1.])])
    for _ in range(100):
        values = [struct.unpack('>d', struct.pack('>Q',
                  (rng.getrandbits(1) << 63) | (rng.randint(1013, 1033) << 52) | rng.getrandbits(52)))[0]
                  for _ in range(10)]
        add("cell", values, ["full_mantissa"])
        add("boundary", values + [up, down], ["full_mantissa"])
    for scale in [1., 2.**100, 2.**-100]:
        for p in ([0., 0., 1., 0., 0., 1., 1., 1., .5, .5],
                  [0., 0., 1., 1., 1., 1., 2., 2., .5, .5],
                  [0., 0., up, 1., 1., down, 2., 2., 1., 1.]):
            values = [x*scale for x in p]
            add("cell", values, ["cancellation", "extreme"])
            add("boundary", values + [.5, .5], ["zero"])
    for kind, values, family in exactness_cases():
        add(kind, values, [family])

    for step in [1., -1., 3., -3., up, -up, 2.**400, 2.**-400]:
        for center in [0, 1]:
            add("affine", [0., step, -.5, 1.5], ["signed_step", "center"], center=center)
            add("affine", [-step*2.**52, step, -.25, .25], ["cancellation", "large_index"],
                index=2**52, center=center)
    for index in [2**53+1, 2**63+7, 2**64-1]:
        add("affine", [-float(index), 1., 0., 0.], ["large_index"], index=index, center=1)
    add("affine", [-0., 1., -0., 0.], ["signed_zero"])
    for step in [up, -up]:
        add("affine", [0., step, 1.5, 1.5], ["signed_step"])
    for step in [1., -1., up, -up]:
        for center in [0, 1]:
            for edge in [-1., 0., 1.]:
                add("affine_sign", [-step*2.**53, step, -.5, edge],
                    ["cancellation", "large_index"], index=2**53+1, center=center)
    for parameter in [-1., 0., 1.]:
        add("affine_sign", [0., 1., parameter, 0.])

    for kind in ["add", "sub", "mul", "div"]:
        for values in ([1., 1., 3., 3.], [-3., -1., 2., 7.], [-up, 1., down, up],
                       [1., up, 2.**-53, 2.**-52], [-0., 0., 1., 2.],
                       [2.**300, 2.**301, 2.**-100, 2.**-99]):
            add(kind, values, ["cancellation"])
        add(kind, [math.nan, 1., 1., 1.], ["nonfinite"], failure="NonFinite")
        add(kind, [math.ulp(0.), 1., 1., 1.], ["subnormal"], failure="Underflow")
    add("div", [1., 1., -1., 1.], failure="Unsupported")
    for values in ([1., 1., -3., -3.], [-1., -1., -3., -3.], [-3., -1., -7., -2.],
                   [-up, 1., -up, -down], [-.0426, .0045, -26.15, -.00732]):
        add("div", values, ["negative_divisor"])
    add("div", [2.**-900, 2.**-900, 2.**900, 2.**900], failure="Underflow")
    add("mul", [2.**-600]*4, ["extreme"], failure="Underflow")
    add("mul", [2.**600]*4, ["extreme"], failure="Overflow")
    add("add", [float.fromhex('0x1.fffffffffffffp+1023')]*4, failure="Overflow")
    add("cross", [math.inf, 1., 1., 1.], ["nonfinite"], failure="NonFinite")
    add("cross", [2.**-600]*4, ["extreme"], failure="Underflow")
    add("cell", [2.**600, 0., 0., 2.**600, 0., 0., 0., 0., 0., 0.], failure="Overflow")
    add("boundary", [math.nan] + [0.]*11, failure="NonFinite")
    add("affine", [0., math.ulp(0.), 0., 1.], failure="Underflow")
    add("affine", [0., 0., 0., 1.], ["zero_step"], failure="InvalidPrecondition")
    for kind in ["add", "sub", "mul", "div", "affine"]:
        add(kind, [0., 1., 1., 0.], ["reversed_interval"], failure="InvalidPrecondition")
    add("affine", [math.inf, 1., 0., 1.], failure="NonFinite")
    add("affine", [0., 2.**1000, 0., 1.], index=2**63, failure="Overflow")
    tiny = 2.**-1022
    add("cross", [tiny, 0., 0., 1.], ["extreme"])
    add("compare", [tiny, tiny], ["zero", "extreme"])
    add("compare", [math.nextafter(tiny, math.inf), tiny], ["subnormal"], failure="Underflow")
    add("mul", [tiny, tiny, 1., 1.], ["extreme"])
    add("mul", [math.nextafter(2.**-500, math.inf)]*4, ["subnormal"], failure="Underflow")
    assert REQUIRED <= kinds.keys() and TAGS <= tags.keys()
    assert all(kinds[k] > 0 for k in REQUIRED) and all(tags[t] > 0 for t in TAGS)
    assert all(signs[s] > 0 for s in ("-1", "0", "1")) and outcomes["resolved"] > 0
    assert all(all(p[s] > 0 for s in ("-1", "0", "1")) for p in populations.values())
    if not all(all(disagreements.get(k, {}).get(s, 0) > 0 for s in ("-1", "0", "1")) for k in DISAGREEMENTS):
        raise ValueError("missing exactness-deciding sign population")
    if not all(negative_division[k] > 0 for k in ("negative", "positive", "mixed")):
        raise ValueError("missing negative-divisor population")
    if not all(invalid_kinds[k] > 0 for k in ("zero_step", "reversed_interval")):
        raise ValueError("missing invalid-precondition population")
    header = "name\tkind\tbits\tindex\tcenter\texpected\ttags\n"
    data = (header + "\n".join(rows) + "\n").encode()
    invalid_data = (header + "\n".join(invalid) + "\n").encode()
    source = Path(__file__).relative_to(ROOT).as_posix()
    manifest = {"generator": source, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "oracle": "Python stdlib Fraction; exact encoded-input polynomial algebra",
                "enclosure_bound": "Exact directed binary64 extrema of the rational image; no tolerance",
                "cases": len(rows), "kinds": dict(kinds), "tags": dict(tags),
                "outcomes": dict(outcomes), "signs": dict(signs), "predicates": populations,
                "binary64_disagreements": disagreements, "negative_division": negative_division,
                "invalid_cases": len(invalid), "invalid_preconditions": invalid_kinds,
                "files": {f"tests/data/geolocation_numeric/{name}": hashlib.sha256(content).hexdigest()
                          for name, content in [("cases.tsv", data), ("invalid.tsv", invalid_data)]}}
    return {"cases.tsv": data, "invalid.tsv": invalid_data,
            "manifest.json": (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()}


def extended_cases():
    rng = random.Random(166403)
    values = [0., -0., 1., -1., math.ulp(0.), -math.ulp(0.),
              1e-300, -1e-300, math.nextafter(1., 2.), math.nextafter(1., 0.)]
    for _ in range(300):
        v = struct.unpack('>d', rng.getrandbits(64).to_bytes(8, 'big'))[0]
        if math.isfinite(v):
            values.append(v)
    lines = ["name\tkind\tbits\tindex\tcenter\texpected\ttags"]
    for i in range(3000):
        a, b = rng.choice(values), rng.choice(values)
        kind = rng.choice(('add', 'mul', 'div', 'cross'))
        if kind == 'div' and b == 0:
            continue
        if kind == 'cross':
            c, d = rng.choice(values), rng.choice(values)
            q = F(a)*F(d)-F(b)*F(c)
            args = [a, b, c, d]
            expected = str((q > 0)-(q < 0))
        else:
            q = F(a)+F(b) if kind == 'add' else F(a)*F(b) if kind == 'mul' else F(a)/F(b)
            args = [a, a, b, b]
            try:
                expected = directed(q, False)+','+directed(q, True)
            except (OverflowError, AssertionError):
                expected = 'Overflow'
        lines.append(f"extended-{i}\t{kind}\t{','.join(map(bits,args))}\t0\t0\t{expected}\textended")
    if len(lines) <= 1:
        raise ValueError('empty extended arithmetic oracle')
    return ('\n'.join(lines)+'\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = generate()
    generated['extended.tsv'] = extended_cases()
    manifest = json.loads(generated['manifest.json'])
    manifest['files']['tests/data/geolocation_numeric/extended.tsv'] = hashlib.sha256(generated['extended.tsv']).hexdigest()
    generated['manifest.json'] = (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode()
    for name, content in generated.items():
        path = DEST / name
        if args.check:
            if not path.is_file() or path.read_bytes() != content:
                raise SystemExit(f"stale or missing fixture: {path.relative_to(ROOT)}")
        else:
            DEST.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    print(f"Fraction fixtures {'checked' if args.check else 'generated'}: "
          f"{json.loads(generated['manifest.json'])['cases']} cases")


if __name__ == "__main__":
    main()
