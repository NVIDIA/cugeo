# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoded Fraction/quadratic-field completion and fixed sampler qualification."""
from collections import Counter
from fractions import Fraction as F
import json
import math
from scripts import geolocation_exact as exact


def descriptors():
    rows = []
    def axes(name, query, **options):
        rows.append({"id": "completion_"+name, "populations": ["completion"], "input": {
            "xaxis": [0, 1], "yaxis": [0, 1], "target": query,
            "options": {"shape": [4, 4], "band": True, "step": [2, 2], **options}}})
    for x in (F(1, 4), F(1, 2), F(3, 4), 1, F(3, 2), F(9, 4), F(15, 4), 4):
        axes("edge_"+str(x).replace("/", "_"), [x/2, F(3, 4)])
    for axis in (0, 1):
        for side in (-1, 1):
            q = [F(3, 4)]*2
            q[axis] = 2+side*F(2)**-51
            axes(f"exterior_{axis}_{side}", q)
        q = [F(1, 4)]*2
        q[axis] = F(9, 8)
        axes(f"one_axis_{axis}", q, shape=[4, 1] if axis == 0 else [1, 4])
        q[axis] = -F(2)**-50
        axes(f"negative_{axis}", q)
    for axis in (0,1):
        for boundary in (F(1,2),F(1)):
            for direction in (-1,1):
                offset, step = [F(0)]*2,[F(1)]*2
                offset[axis],step[axis] = boundary,direction*F(2)**-60
                axes(f"tiny_{axis}_{boundary}_{direction}".replace("/","_"), [F(1,4)]*2,
                     offset=offset,step=step,shape=[4,4] if boundary == F(1,2) else [4,1] if axis == 0 else [1,4])
    for center in (False, True):
        axes("signed_"+str(center), [F(3, 4), F(1, 4)],
             offset=[4, -1], step=[-2, 3], center=center)
    axes("cancellation", [F(1, 3), F(1, 3)], step=[3, 3], offset=[-1, -1])
    rows.append({"id": "completion_exact_cancel", "populations": ["completion"], "input": {
        "xaxis": [0,3], "yaxis": [0,3], "target": [1,1],
        "options": {"shape": [2,2], "band": True, "offset": [-1,-1], "step": [3,3]}}})
    for name, target in (("irrational", [F(1, 2)]*2), ("spent", [F(9, 16), F(3, 8)])):
        nodes = ([(0, 0), (1, 0), (1, 1), (3, 3)] if name == "spent"
                 else [(0, 0), (1, 0), (0, 1), (F(9, 8), F(5, 4))])
        rows.append({"id": "completion_"+name, "populations": ["completion"], "input": {
            "x": [[p[0] for p in nodes[:2]], [p[0] for p in nodes[2:]]],
            "y": [[p[1] for p in nodes[:2]], [p[1] for p in nodes[2:]]], "target": target,
            "options": {"shape": [2, 2], "band": True}}})
    rows.append({"id": "completion_lower_spent", "populations": ["completion"], "input": {
        "x": [[0,1],[1,3]], "y": [[0,0],[1,3]], "target": [F(9,16),F(3,8)],
        "options": {"shape": [1,2], "band": True, "center": True,
                    "offset": [F(1,2),0], "step": [1,F(1,2)]}}})
    return rows


def floor(value, extent):
    lo, hi = 0, extent
    while hi-lo > 1:
        middle = (hi+lo)//2
        if value < middle:
            hi = middle
        else:
            lo = middle
    return lo


def neighbors(value, extent, bilinear):
    if not bilinear:
        return [floor(value, extent)]*2
    index = max(0, min(extent-1, value-F(1, 2)))
    lo = floor(index, extent)
    return [lo, lo if index == lo else lo+1]


def sampler_interval(source, shape, pairs, values, c):
    # Monotone IEEE RN at each actual scalar node, on independent rational bounds.
    def rounded(pair, dtype="f64"):
        return [c.decode(c.bits(v, dtype), dtype) for v in pair]
    def add(a, b):
        return rounded([a[0]+b[0], a[1]+b[1]])
    def mul(a, b):
        values = [x*y for x in a for y in b]
        return rounded([min(values), max(values)])
    weights = []
    for bounds, extent, pair in zip(source, shape, pairs):
        center = rounded([v-F(1, 2) for v in bounds])
        center = [max(0, min(extent-1, v)) for v in center]
        # The fixture's exact footprint is verified separately by the native test.
        lo = pair[0]
        weights.append([F(0)]*2 if pair[0] == pair[1] else rounded([max(0,min(1,v-lo)) for v in center]))
    x, y = weights
    one = lambda w: rounded([1-w[1], 1-w[0]])
    top = add(mul([values[0]]*2, one(x)), mul([values[1]]*2, x))
    bottom = add(mul([values[2]]*2, one(x)), mul([values[3]]*2, x))
    value = add(mul(top, one(y)), mul(bottom, y))
    return [rounded(value, dtype) for dtype in ("f32", "f64")]+[[F(round(max(0,min(255,v)))) for v in value]]


def projection(records, c):
    c.verify(records)
    rows, population = [], Counter()
    raw = lambda v: "["+", ".join("0x"+x for x in v)+"]"
    array = lambda v: "["+", ".join(v)+"]"
    for case in records:
        if case["scope"] != "descriptor":
            continue
        inp, expected = case["input"], case["expected"]
        for requested in (False, True):
            effective = requested and min(inp["shape"]) > 1
            kind = expected["classification"].title()
            if expected["exact"]["continua"]:
                kind = "Unresolved"
            if kind == "Unique":
                kind = "Outside" if expected["exact"]["outside_points"] else "Sample"
            tight, envelope, pairs, pixels, values = [], [], [], [[0]*2]*3, [0]*4
            if kind == "Sample":
                point = expected["exact"]["points"][0]
                tight = [c.bracket(v) for v in point]
                for k, bracket in enumerate(tight):
                    lo, hi = map(c.decode, bracket)
                    # Any accepted source interval fits map's two neighbors;
                    # its endpoints are within two quanta of the exact root.
                    neighbor = lambda v,d: math.nextafter(math.nextafter(float(v),d),d)
                    envelope.append([F(neighbor(lo,-math.inf)) if lo else lo, F(neighbor(hi,math.inf))])
                    pairs.append(neighbors(point[k], inp["shape"][k], effective))
                if effective:
                    values = [7+3*x+11*y+7*x*y for y in pairs[1] for x in pairs[0]]
                    pixels = sampler_interval(envelope, inp["shape"], pairs, values, c)
                population.update(["effective_bilinear" if effective else "effective_nearest"])
            population.update([kind, "descriptors"])
            population["one_axis"] += requested and not effective
            population["required"] += case["source"].startswith("completion_")
            rows.append("CompletionFixture { id: "+json.dumps(case["id"])+", query: "+raw(inp["target"])+
                ", requested: Interpolation::"+("Bilinear" if requested else "Nearest")+
                ", kind: "+json.dumps(kind)+", required: "+str(case["source"].startswith("completion_")).lower()+
                ", tight: "+array(raw(v) for v in (tight or [[c.bits(0)]*2]*2))+
                ", envelope: "+array(raw([c.bits(v) for v in axis]) for axis in (envelope or [[F(0)]*2]*2))+
                ", footprint: "+str(pairs or [[0]*2]*2)+
                ", values: "+raw([c.bits(v) for v in values])+", pixels: "+array(raw([c.bits(v) for v in axis]) for axis in pixels)+" },")
    for tag in ("Sample", "Absent", "Outside", "Ambiguous", "Unresolved", "effective_nearest", "effective_bilinear", "one_axis", "required"):
        c.require(population[tag] > 0, "empty completion population: "+tag)
    return "\n".join(["// Generated by scripts/generate_geolocation_encoded.py.",
        "const COMPLETION: &[CompletionFixture] = &[", *rows, "];", *boundaries(c)])+"\n", dict(population)


def boundaries(c):
    rows = ["const BOUNDARIES: &[BoundaryFixture] = &["]
    shapes = [("affine_half", [(0,0),(1,0),(0,1),(1,1)], [F(1,2)]*2),
              ("affine", [(0,0),(1,0),(0,1),(1,1)], [F(1,4)]*2),
              ("linear", [(0,0),(1,0),(0,1),(2,1)], [F(3,8),F(1,2)]),
              ("quadratic", [(0,0),(1,0),(1,1),(3,3)], [F(9,16),F(3,8)])]
    for name, nodes, query in shapes:
        points = exact.solve_cell(nodes, query, (0,2,0,2))["points"]
        c.require(len(points) == 1, "boundary control needs a unique root")
        uv = points[0]
        for index in (2**53+1, 2**63+1, 2**64-1):
            for center in (False, True):
                for signed in (-1, 1):
                    offset = 0 if signed > 0 else F(2)**64
                    for half in (False, True):
                        for k in (0,1):
                            edge = index if signed > 0 else 2**64-index
                            physical = offset+signed*(index+F(center,2)+uv[k])
                            order = { -1:"Less", 0:"Equal", 1:"Greater"}[exact.sign(physical-edge-F(half,2))]
                            raw = lambda v: "["+", ".join("0x"+c.bits(x) for x in v)+"]"
                            rows.append("BoundaryFixture { solver: "+json.dumps(name)+", nodes: ["+
                                ", ".join(raw(p) for p in nodes)+"], query: "+raw(query)+
                                f", parameter: 0x{c.bracket(uv[k])[0]}, physical: {raw([c.decode(b) for b in c.bracket(physical)])}, edge_bounds: {raw([c.decode(b) for b in c.bracket(F(edge)+F(half,2))])}, k: {k}, axis: SourceAxis {{ offset: f64::from_bits(0x{c.bits(offset)}), step: {signed}.0, index: {index}, center: {str(center).lower()}, extent: {2**64-1} }}, "+
                                f"edge: SourceBoundary {{ integer: {edge}, half: {str(half).lower()} }}, expected: Ordering::{order} }},")
    return [*rows, "];"]
