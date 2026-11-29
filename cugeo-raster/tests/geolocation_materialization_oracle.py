# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact encoded-input roots and independent sampler bounds for host tests."""

from fractions import Fraction as F
import json
import math
import sys

from scripts import generate_geolocation_encoded as encoded
from scripts import geolocation_completion as sampling
from scripts import geolocation_exact as exact


def decode(bits):
    return encoded.decode(f"{bits:016x}")


def rational(value):
    value = exact.as_q(value)
    if value.b:
        raise ValueError("rational regression input has an irrational root")
    return value.a


def qualify(case):
    nodes = [tuple(map(decode, p)) for p in case["nodes"]]
    query, offset, step = (list(map(decode, case[key])) for key in ("query", "offset", "step"))
    width, height = case.get("node_shape", [2, 2])
    x, y = ([[nodes[j * width + i][k] for i in range(width)] for j in range(height)] for k in range(2))
    roots = exact.solve_grid(x, y, query, case.get("source_shape", [2, 2]), offset, step, case["center"])
    if case.get("roots_only"):
        result = {"kind": roots["kind"], "points": [[float(rational(v)) for v in p] for p in roots["points"]]}
        if len(nodes) == 4:
            poly = exact.polys(exact.coefficients(nodes), query)[0]
            result["degree"] = next((2-i for i, v in enumerate(poly) if v), -1)
        return result
    all_roots = exact.solve_cell(nodes, query, (-4, 4, -4, 4))
    if all_roots["kind"] != "finite" or len(all_roots["points"]) != 2:
        raise ValueError("near-fold family lost distinct complete roots")
    if roots["kind"] != "finite" or len(roots["points"]) != 1:
        raise ValueError("regression requires one closed-domain inverse")
    point = list(map(rational, roots["points"][0]))
    if not all(0 <= p < 2 for p in point):
        raise ValueError("regression requires a covered inverse")
    envelope = []
    for p in point:
        if (2 * p).denominator == 1:
            envelope.append([p, p])
        else:
            adjacent = lambda direction: F(math.nextafter(math.nextafter(float(p), direction), direction))
            envelope.append([adjacent(-math.inf), adjacent(math.inf)])
    pixels = list(map(decode, case["pixels"]))
    results = []
    for bilinear in (False, True):
        pairs = [sampling.neighbors(p, 2, bilinear) for p in point]
        if bilinear:
            values = [pixels[j * 2 + i] for j in pairs[1] for i in pairs[0]]
            bounds = sampling.sampler_interval(envelope, [2, 2], pairs, values, encoded)[0]
        else:
            value = pixels[pairs[1][0] * 2 + pairs[0][0]]
            bounds = [value, value]
        results.append([float(v) for v in bounds])
    return {"point": [float(p) for p in point],
            "coordinates": [[float(v) for v in axis] for axis in envelope], "samples": results,
            "all_roots": [[str(rational(v)) for v in p] for p in all_roots["points"]]}


cases = json.load(sys.stdin)
if not cases:
    raise ValueError("empty materialization comparison population")
json.dump([qualify(case) for case in cases], sys.stdout)
