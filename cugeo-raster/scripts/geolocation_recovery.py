# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent encoded-bit cell recovery projections for the fixture generator."""

from collections import Counter
from fractions import Fraction as F
import json

from scripts import geolocation_exact as exact


def descriptors():
    records = [{"id": "eligible_fold_"+name, "populations": ["fold", "clipped_domain"]+
                (["irrational"] if name == "irrational" else ["absence"] if name == "absent" else []),
             "input": {"x": [[0, 1], [1, 2]], "y": [[0, 0], [0, 1]], "target": [1, product],
                       "options": {"shape": [2, 2], "band": True, "offset": offset, "step": step}}}
            for name, product, offset, step in (
                ("rational", F(3, 16), [0, 0], [1, 1]),
                ("irrational", F(1, 8), [0, 0], [1, 1]),
                ("signed", F(3, 16), [1, 1], [-1, -1]),
                ("absent", F(5, 16), [0, 0], [1, 1]))]
    records.append({"id": "eligible_fold_asymmetric", "populations": ["fold", "clipped_domain"],
                    "input": {"x": [[0, 1], [2, 3]], "y": [[0, 0], [0, 1]], "target": [1, F(3,32)],
                              "options": {"shape": [3, 2], "band": True, "offset": [1, 1], "step": [2, -1]}}})
    return records+linear_descriptors()


def linear_descriptors():
    records = []
    def add(name, target, x=None, y=None, **options):
        records.append({"id": "linear_"+name, "populations": ["linear_recovery"], "input": {
            "x": x if x is not None else [[0,1],[0,2]], "y": y if y is not None else [[0,0],[1,1]],
            "target": target, "options": {"shape": [2,2], "band": True, **options}}})
    for name, q in (("thirds", [1,F(1,2)]), ("fallback", [0,F(1,2)]), ("corner", [0,0]),
                    ("outer", [6,2]), ("exterior", [F(25,4),2])):
        add(name, q)
    add("negative_pivot", [-F(3,4),F(1,2)], center=True, offset=[F(1,2),0])
    add("negative_b", [-1,F(1,2)], x=[[0,-1],[0,-2]])
    add("constant", [1,0], x=[[0,0],[0,1]])
    add("zero_vector", [0,1], x=[[0,0],[0,1]], y=[[0,0],[0,0]])
    for k in range(2):
        for j,(o,s,center) in enumerate(((-1,3,False),(2,-3,False),(F(-5,2),3,True),(F(7,2),-3,True))):
            for name, edge in (("low", F(1,2) if k == 0 else F(1)), ("high", F(1) if k == 0 else F(2)),
                    ("below", F(1,2)-F(2)**-54 if k == 0 else F(1)-F(2)**-53),
                    ("above", F(1)+F(2)**-52 if k == 0 else F(2)+F(2)**-51)):
                offset, step, shape = [0,0], [1,1], [2,2]
                offset[k], step[k], shape[k] = o,s,1
                add(f"axis{k}_{j}_{name}", [edge,F(1,2)] if k == 0 else [1,edge],
                    y=[[0,0],[1,1]] if k == 0 else [[0,0],[3,3]],
                    offset=offset, step=step, shape=shape, center=center)
            queries = [(F(3,8),F(1,8)+F(2)**-55),(F(3,4),F(1,8)-F(2)**-56)] if k == 0 else [
                (F(1,8)+F(2)**-55,F(9,8)),(F(1,8)-F(2)**-56,F(17,8))]
            for name,query in zip(("below","above"),queries):
                add(f"sliver{k}_{j}_{name}", query, y=[[0,0],[1,1]] if k == 0 else [[0,1],[3,5]],
                    offset=offset, step=step, shape=shape, center=center)
    return records


def witnesses(corpus, encoded):
    records = []
    pending = []
    def add(name, nodes, query, axes=None, band=None, descriptor="", index=(0, 0)):
        axes = axes or [[0, 1, 0, False, 2]]*2
        records.append({"id": name, "nodes": [[corpus.bits(v) for v in p] for p in nodes],
                        "query": list(map(corpus.bits, query)), "axes": [[corpus.bits(o), corpus.bits(s), i, c, e]
                            for o, s, i, c, e in axes], "band": [list(map(corpus.bits, b)) for b in (band or [[0, 1]]*2)],
                        "descriptor": descriptor, "index": list(index)})
    selected = {"two_roots/f64", "irrational_eighth/f64", "irrational_near_fold/f64",
                "negative_discriminant/f64", "double_root/f64", "zero_recovery/f64",
                "extraneous_resultant/f64", "overlapping-brackets", "constant-eliminant", "affine_identity/f64", "constant/f64"}
    for c in corpus.quadratic_witnesses():
        if c["id"] in selected:
            options = {"axes": [[0,1,0,False,2],[2,1,0,False,4]], "band": [[0,1],[-2,2]]} if c["id"] == "overlapping-brackets" else {}
            add(c["id"], [[corpus.decode(v) for v in p] for p in c["nodes"]], list(map(corpus.decode, c["query"])), **options)
    fold = corpus.source.FOLD
    add("negative-denominator", [(-x,y) for x,y in fold], [-1, F(3,16)])
    add("second-component-recovery", [(y,x) for x,y in fold], [F(3,16),1])
    add("valid_then_singular", [(0, 0), (0, 1), (1, 0), (0, 1)], [0, 0])
    add("valid_then_extraneous_zero_vector", [(0, 0), (0, 1), (1, 1), (0, 1)], [0, 0])
    # Sum 1 and product 2/9 force the exact rational pair (1/3,2/3).
    thirds = [(x, 9*y) for x, y in fold]
    for name, offset, step, center in (("thirds-15", -1, 3, False), ("thirds-16", 2, -3, False),
                                      ("thirds-17", F(-5, 2), 3, True), ("thirds-18", F(7, 2), -3, True)):
        add(name, thirds, [1, 2], [[offset, step, 0, center, 1]]*2)
    for name, axes in (("line", [[F(-1, 4), 1, 0, False, 0], [0, 1, 0, False, 2]]),
                       ("point", [[F(-1, 4), 1, 0, False, 0], [F(-3, 4), 1, 0, False, 0]]),
                       ("u64-index", [[-F(2)**53, 1, 2**53+1, True, 1], [0, 1, 0, False, 2]]),
                       ("u64-edge", [[F(2)**53, 1, 0, False, 2**53+1], [0, 1, 0, False, 2]])):
        add(name, fold, [1, F(-3, 4)] if name == "u64-index" else [1,0] if name == "u64-edge" else [1, F(3, 16)], axes, [[F(-1, 2), F(3, 2)]]*2)
    add("u64-edge-exterior", fold, [2,F(3,4)], [[F(2)**53,1,0,False,2**53+1],[0,1,0,False,2]], [[0,2]]*2)
    # On u+v=1, Y=(9+epsilon)*u*v straddles the exact third edges.
    for name, epsilon in (("sliver-24", F(2)**-100), ("sliver-25", -F(2)**-100)):
        add(name, [(0,epsilon),(1,0),(1,0),(2,9)], [1,2],
            [[-1, 3, 0, False, 1]]*2)
    for c in encoded:
        if c["scope"] != "descriptor":
            continue
        inp, nx = c["input"], c["input"]["node_shape"][1]
        planes = [[corpus.decode(v, inp[k]["dtype"]) for v in inp[k]["bits"]] for k in ("x", "y")]
        for (i, j), domain, kind in corpus.native_cells(c):
            if kind != "Finite":
                continue
            nodes = [[planes[k][a if k == 0 else b] if inp["form"] == "axes" else planes[k][b*nx+a]
                      for k in range(2)] for a, b in ((i, j), (i+1, j), (i, j+1), (i+1, j+1))]
            co = exact.coefficients(nodes)
            quadratic = bool(exact.polys(co, list(map(corpus.decode, inp["target"])))[0][0])
            if not quadratic and not any(co[3]):
                continue
            axes = [[corpus.decode(inp["offset"][k]), corpus.decode(inp["step"][k]), (i,j)[k], inp["center"], inp["shape"][k]]
                    for k in range(2)]
            band = [[F(-1, 2) if inp["center"] and ij == 0 else 0,
                     (F(3, 2) if inp["center"] else 2) if ij == inp["node_shape"][1-k]-2 else 1]
                    for k, ij in enumerate((i,j))]
            add(c["id"]+f"/{i}/{j}", nodes, list(map(corpus.decode, inp["target"])), axes, band, c["id"], (i,j))
            if not quadratic:
                pending.append(records.pop())
    add("u64-index-v", fold, [1,F(-3,4)], [[0,1,0,False,2],[-F(2)**53,1,2**53+1,True,1]], [[F(-1,2),F(3,2)]]*2)
    add("u64-edge-v", fold, [1,0], [[0,1,0,False,2],[F(2)**53,1,0,False,2**53+1]], [[F(-1,2),F(3,2)]]*2)
    add("u64-edge-exterior-v", fold, [2,F(3,4)], [[0,1,0,False,2],[F(2)**53,1,0,False,2**53+1]], [[0,2]]*2)
    records.extend(pending)
    linear = [(0,0),(1,0),(0,1),(2,1)]
    add("linear-negative-both", linear, [-F(1,4),-F(3,2)], [[0,1,0,False,2],[2,1,0,False,4]], [[-2,2]]*2)
    for point in (False, True):
        add("linear-point" if point else "linear-line", linear, [F(1,2),F(1,2)],
            [[-1,3,0,False,0],[-F(1,2),1,0,False,0] if point else [0,1,0,False,2]])
    for k in range(2):
        for extent in (False,True):
            for outside in (False,True):
                axes = [[0,1,0,False,2],[0,1,0,False,2]]
                axes[k] = [F(2)**53,1,0,False,2**53+1] if extent else [-F(2)**53,1,2**53+1,True,1]
                z = (F(3,2) if outside else F(1)) if extent else (-F(1,4) if outside else -F(1,2))
                query = [z*F(3,2),F(1,2)] if k == 0 else [0,z]
                add(f"linear-u64-{k}-{int(extent)}-{int(outside)}", linear, query, axes, [[F(-1,2),F(3,2)]]*2)
    return records


def facts(corpus, case):
    nodes = [[corpus.decode(v) for v in p] for p in case["nodes"]]
    query = list(map(corpus.decode, case["query"]))
    co = exact.coefficients(nodes)
    a, b, c = exact.polys(co, query)[0]
    disc = b*b-4*a*c
    degree = ("Linear" if b else "Constant" if c else "Zero") if not a else "Quadratic"
    kind = ("Finite" if b else "Absent" if c else "Zero") if not a else (
        "Absent" if disc < 0 else "Repeated" if not disc else "Finite")
    roots = sorted(exact.quadratic((a,b,c))) if kind == "Finite" else []
    if any(all(co[2][k]+co[3][k]*u == 0 for k in range(2)) for u in roots):
        kind = "ZeroRecovery"
    domain = []
    for (o,s,i,center,e), band in zip(case["axes"], case["band"]):
        o,s = corpus.decode(o), corpus.decode(s)
        ends = sorted((F(edge)-o)/s-i-F(center,2) for edge in (0,e))
        domain.extend([max(corpus.decode(band[0]), ends[0]), min(corpus.decode(band[1]), ends[1])])
    sol = exact.solve_cell(nodes, query, domain)
    points = sorted(sol["points"], key=lambda p:p[0]) if kind == "Finite" else []
    if kind == "Finite" and not points:
        kind = "Absent"
    physical = [[exact.sign(corpus.decode(o)+corpus.decode(s)*(i+F(center,2)+p[k])-edge)
                 for k,(o,s,i,center,e) in enumerate(case["axes"]) for edge in (0,e)] for p in points]
    tags = {"descriptor" if case["descriptor"] else "mathematical", kind, degree}
    if case["descriptor"] and degree in ("Linear", "Constant"):
        tags.add("descriptor_"+degree)
        if case["descriptor"].startswith("linear_"):
            tags.add("new_descriptor_"+degree)
    if points:
        tags.add("two" if len(points) == 2 else "one")
        tags.add("irrational" if any(exact.as_q(v).b for p in points for v in p) else "rational")
    if case["descriptor"].startswith("eligible_fold") and points:
        tags.add("eligible_fold")
    for tag, condition in (("signed", any(corpus.decode(a[1]) < 0 for a in case["axes"])),
            ("u64_index", any(a[2] > 2**53 for a in case["axes"])),
            ("u64_extent", any(a[4] > 2**53 for a in case["axes"])),
            ("u64_index_v", bool(points) and case["axes"][1][2] > 2**53),
            ("u64_extent_v", bool(points) and case["axes"][1][4] > 2**53),
            ("asymmetric_descriptor", bool(case["descriptor"] and points) and nodes[1] != nodes[2] and case["axes"][0] != case["axes"][1]),
            ("boundary_equality", any(0 in p for p in physical)),
            ("line", len(points) > 0 and sum(domain[k] == domain[k+1] for k in (0,2)) == 1),
            ("point", len(points) > 0 and domain[0] == domain[1] and domain[2] == domain[3]),
            ("close", len(points) == 2 and corpus.decode(corpus.bracket(points[0][0])[1]) >= corpus.decode(corpus.bracket(points[1][0])[0]))):
        if condition:
            tags.add(tag)
    if degree == "Linear" and points and any(co[3]):
        # exact.polys negates cross(E+B*u,C+D*u); recovery h uses raw native b.
        native_b = -b
        h = [native_b*(co[2][k]+co[3][k]*points[0][0]) for k in range(2)]
        pivot = next(k for k in range(2) if h[k] != 0)
        tags.update(tag for tag, condition in (("linear_negative_b", native_b < 0),
            ("linear_negative_pivot", h[pivot] < 0), ("linear_fallback", pivot == 1),
            ("linear_line", "line" in tags), ("linear_point", "point" in tags)) if condition)
        tags.update(f"linear_u64_{name}_{k}" for k in range(2) for name,j in (("index",2),("extent",4))
                    if case["axes"][k][j] > 2**53)
    if kind == "Absent" and ((a and disc > 0) or b):
        band = [corpus.decode(v) for pair in case["band"] for v in pair]
        outer = [corpus.decode(corpus.bracket(v)[k%2]) for k,v in enumerate(domain)]
        for p in exact.solve_cell(nodes, query, band)["points"]:
            if exact.point_in(p, outer):
                tags.add("sliver")
                if not a and b and case["descriptor"]:
                    tags.update("linear_sliver_"+str(k) for k in range(2) if not domain[2*k] <= p[k] <= domain[2*k+1])
    return kind, points, physical, tags


LINEAR_POPULATIONS = ("linear_negative_b", "linear_negative_pivot", "linear_fallback", "linear_u64_index_0",
    "linear_u64_extent_0", "linear_u64_index_1", "linear_u64_extent_1", "linear_line", "linear_point")
POPULATIONS = (*LINEAR_POPULATIONS, "descriptor", "mathematical", "eligible_fold", "Finite", "Absent", "Repeated", "Linear", "Constant", "descriptor_Linear", "descriptor_Constant", "new_descriptor_Linear", "new_descriptor_Constant", "linear_sliver_0", "linear_sliver_1", "Zero", "ZeroRecovery", "one", "two", "irrational", "rational", "signed", "u64_index", "u64_extent", "u64_index_v", "u64_extent_v", "asymmetric_descriptor", "boundary_equality", "line", "point", "close", "sliver")


def projection(corpus, encoded, records=None):
    corpus.verify(encoded)
    known = {c["id"]:c for c in witnesses(corpus, encoded)}
    records = list(known.values()) if records is None else records
    corpus.require(bool(records), "empty recovery witnesses")
    rows, seen, population = [], set(), Counter()
    def raw(x):
        return "["+", ".join(raw(v) if isinstance(v,(list,tuple)) else "0x"+v for v in x)+"]"
    for case in records:
        name = case["id"]
        corpus.require(name in known and name not in seen, "unknown/duplicate recovery witness")
        corpus.require(case == known[name], "recovery witness input differs")
        seen.add(name)
        kind, points, physical, tags = facts(corpus, case)
        population.update(tags)
        co = exact.coefficients([[corpus.decode(v) for v in p] for p in case["nodes"]])
        poly = exact.polys(co, list(map(corpus.decode, case["query"])))[0]
        degree = ("Linear" if poly[1] else "Constant" if poly[2] else "Zero") if not poly[0] else "Quadratic"
        candidates = sorted(exact.quadratic(poly))
        identities = ["Some(quadratic::Identity::"+("Lower" if p[0] == candidates[0] else "Upper")+")" if poly[0] else "None" for p in points]
        order = lambda v: "Ordering::"+{-1:"Less",0:"Equal",1:"Greater"}[exact.sign(v)]
        axes = [f"SourceAxis {{ offset: f64::from_bits(0x{o}), step: f64::from_bits(0x{s}), index: {i}, center: {str(c).lower()}, extent: {e} }}"
                for o,s,i,c,e in case["axes"]]
        rows.append("RecoveryFixture { id: "+json.dumps(name)+", descriptor: "+json.dumps(case["descriptor"])+
            ", index: "+str(case["index"])+", nodes: "+raw(case["nodes"])+", query: "+raw(case["query"])+
            ", axes: ["+", ".join(axes)+"], band: "+raw(case["band"])+", kind: "+json.dumps(kind)+", degree: "+json.dumps(degree)+
            ", tight: &"+raw([[corpus.bracket(v) for v in p] for p in points])+", identities: &["+", ".join(identities)+
            "], half: &["+", ".join("["+", ".join(order(v-F(1,2)) for v in p)+"]" for p in points)+"], physical: &["+
            ", ".join("["+", ".join("Ordering::"+{-1:"Less",0:"Equal",1:"Greater"}[v] for v in p)+"]" for p in physical)+
            "], linear: &"+json.dumps(sorted(tags.intersection(LINEAR_POPULATIONS)))+" },")
    corpus.require(seen == set(known), "missing recovery witnesses")
    missing = [tag for tag in POPULATIONS if population[tag] == 0]
    corpus.require(not missing, "empty recovery populations: "+", ".join(missing))
    population["cases"] = len(records)
    return "\n".join(["// Generated by scripts/generate_geolocation_encoded.py.", "const RECOVERY: &[RecoveryFixture] = &[", *rows, "];",
        "const LINEAR_POPULATIONS: &[&str] = &"+json.dumps(LINEAR_POPULATIONS)+";"])+"\n", dict(population)
