# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoded-input exact root sets for private complete-search qualification."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json

from scripts import geolocation_exact as exact


def descriptors():
    records = []
    def dense(name, x, y, target, **options):
        records.append({"id": "search_"+name, "populations": ["search"], "input": {
            "x": x, "y": y, "target": target,
            "options": {"shape": [len(x[0]), len(x)], "band": True, **options}}})
    def smooth(u, v):
        return (u+u*v/4, v+u*v/8)
    for name, nx, ny, uv in (("nonlinear", 3, 3, (F(1,4), F(1,4))),
            ("vertical", 3, 2, (1, F(1,4))), ("horizontal", 2, 3, (F(1,4), 1)),
            ("vertical_extended", 3, 2, (1, F(3,2))),
            ("horizontal_extended", 2, 3, (F(3,2), 1)), ("corner", 3, 3, (1,1))):
        points = [[smooth(F(i), F(j)) for i in range(nx)] for j in range(ny)]
        dense(name, [[p[0] for p in r] for r in points], [[p[1] for p in r] for r in points], smooth(*uv))
    dense("spent", [[0,1],[1,3]], [[0,0],[1,3]], [F(9,16),F(3,8)], shape=[2,2])
    dense("spent_repeated", [[0,1,0,1],[1,3,1,3]], [[0,0,0,0],[1,3,1,3]],
          [F(9,16),F(3,8)], shape=[4,2])
    for name, x, special_index, target in (
            ("uncertain_first", [0,1,2,3], 0, (F(5,2),F(1,2))),
            ("uncertain_then_pair", [0,1,2,1,0], 0, (F(3,2),F(1,2))),
            ("remote", [0,1,2,0,1], None, (F(1,2),F(1,2))),
            ("adjacent_near", [0,1,0], None, (1-F(2)**-53,F(1,2)))):
        records.append({"id": "search_"+name, "populations": ["search"], "input": {
            "xaxis": x, "yaxis": [0,1], "target": target, "options": {
                "shape": [len(x)-1,1], "band": True,
                **({"special": "inf", "special_index": special_index} if special_index is not None else {})}}})
    records.append({"id": "search_gap3", "populations": ["search"], "input": {
        "xaxis": [0,1,5,1,0], "yaxis": [0,1], "target": [1,F(1,2)],
        "options": {"shape": [4,1], "band": True}}})
    for name, x, y in (("adjacent_one", [[0,1,2],[1,2,3]], [[0,0,0],[0,1,1]]),
                       ("adjacent_zero", [[2,1,0],[3,2,1]], [[0,0,0],[1,1,0]])):
        dense(name, x, y, [F(5,4),F(1,4)], shape=[3,2])
    return records


POPULATIONS = ("Absent", "Unique", "Ambiguous", "Unresolved", "Same", "Distinct", "nonlinear",
               "extended_edge", "corner", "spent", "uncertain_first", "uncertain_then_pair",
               "no_cells", "all_empty", "all_hole", "other", "capability_gap")


def projection(records, corpus):
    corpus.verify(records)
    rows, gaps, population = [], [], Counter()
    raw = lambda values: "["+", ".join("0x"+v for v in values)+"]"
    array = lambda values: "["+", ".join(values)+"]"
    for case in records:
        if case["scope"] != "descriptor":
            continue
        inp, reports = case["input"], []
        cells = list(corpus.native_cells(case))
        topology = ("no_cells" if not cells else "all_empty" if all(c[2] == "Empty" for c in cells)
                    else "all_hole" if all(c[2] == "Hole" for c in cells) else "other")
        population.update([topology, "descriptors"])
        gap = False
        planes = [[corpus.decode(v, inp[k]["dtype"]) for v in inp[k]["bits"]] for k in ("x", "y")]
        query = list(map(corpus.decode, inp["target"]))
        for (i,j), domain, kind in cells:
            if kind != "Finite":
                continue
            nx = inp["node_shape"][1]
            nodes = [tuple(planes[k][a if k == 0 else b] if inp["form"] == "axes" else planes[k][b*nx+a]
                           for k in range(2)) for a,b in ((i,j),(i+1,j),(i,j+1),(i+1,j+1))]
            solution = exact.solve_cell(nodes, query, domain)
            gap |= bool(solution["continua"])
            for uv in solution["points"]:
                physical = tuple(corpus.decode(inp["offset"][k])+corpus.decode(inp["step"][k])*(
                    (i,j)[k]+F(inp["center"],2)+uv[k]) for k in range(2))
                reports.append(((i,j), uv, physical))
        roots = exact.unique([p for _,_,p in reports])
        corpus.require(gap == bool(case["expected"]["exact"]["continua"]), "search continuum projection differs")
        if not gap:
            corpus.require(exact.same_points(roots, case["expected"]["exact"]["points"]), "search projection lost roots")
        kind = "Unresolved" if gap else case["expected"]["classification"].title()
        if case["source"] == "search_uncertain_then_pair":
            corpus.require(kind == "Ambiguous" and case["expected"]["unresolved_cells"],
                           "uncertainty-before-pair requires two distinct later roots")
        population["capability_gap" if gap else kind] += 1
        for tag in ("nonlinear", "corner", "spent", "uncertain_first", "uncertain_then_pair"):
            population[tag] += case["source"].startswith("search_"+tag)
        pairs = []
        for a,b in combinations(range(len(reports)),2):
            if reports[a][0] == reports[b][0]:
                continue
            same = exact.point_equal(reports[a][2], reports[b][2])
            relation = "Same" if same else "Distinct"
            population[relation] += 1
            if same and any(v < 0 or v > 1 for v in (*reports[a][1], *reports[b][1])):
                population["extended_edge"] += 1
            pairs.append(f"({a}, {b}, Relation::{relation})")
        if case["source"] == "search_spent":
            nodes = list(zip(planes[0], planes[1]))
            a,b,c = [-v for v in exact.polys(exact.coefficients(nodes), query)[0]]
            corpus.require((a,b,c) == (2,F(1,4),F(-3,16)), "spent-work eliminant")
            corpus.require(exact.same_points([uv for _,uv,_ in reports], [(F(1,4),F(1,4))]), "spent-work admitted root")
            radius = 1+max(abs(b/a),abs(c/a))
            corpus.require(radius >= 1 and all(1-d*radius <= 0 <= 1+d*radius for d in (1,2)),
                           "initial recovery denominators must straddle zero")
        encoded_roots = ["Root { index: "+str(list(ij))+", tight: "+array(raw(corpus.bracket(v)) for v in uv)+" }"
                         for ij,uv,_ in reports]
        (gaps if gap else rows).append("SearchFixture { id: "+json.dumps(case["id"])+", query: "+raw(inp["target"])+
                    ", kind: "+json.dumps(kind)+", topology: "+json.dumps(topology)+
                    ", roots: &"+array(encoded_roots)+", pairs: &"+array(pairs)+" },")
    for tag in POPULATIONS:
        corpus.require(population[tag] > 0, "empty search population: "+tag)
    probes = []
    for axis in (0,1):
        for invalid in ("7ff8000000000000", "7ff0000000000000", "fff0000000000000"):
            query = [corpus.bits(0)]*2
            query[axis] = invalid
            corpus.require(any(not isinstance(corpus.decode(v), F) for v in query), "finite query precondition control")
            probes.append(raw(query)+",")
    return "\n".join(["// Generated by scripts/generate_geolocation_encoded.py.",
                      "const SEARCH: &[SearchFixture] = &[", *rows, "];",
                      "const GAPS: &[SearchFixture] = &[", *gaps, "];",
                      "const NONFINITE_QUERIES: &[[u64; 2]] = &[", *probes, "];"])+"\n", dict(population)
