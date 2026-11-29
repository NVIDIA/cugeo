# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact encoded-input oracle fixtures; finite geometry and contract adjuncts.

IEEE bit strings use most-significant-byte-first notation, independent of host
endianness. Isolated finite roots have exact or adjacent binary64 brackets.
Nonfinite cells contribute unresolved involvement, never invented roots.
Grid shape is [width, height]; node_shape is [rows, columns]. Each source ID
belongs to its source_generator, with paths relative to the library root.
"""

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

from scripts import generate_geolocation_oracle as source
from scripts import geolocation_exact as exact
from scripts import geolocation_recovery as recovery
from scripts import geolocation_bounds
from scripts import geolocation_search as search
from scripts import geolocation_completion as completion

ROOT = source.ROOT
DEFAULT = ROOT / "tests/data/geolocation_encoded"
RUST_HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    "// SPDX-License-Identifier: Apache-2.0\n\n"
)
FORMATS = {"f32": (8, 23), "f64": (11, 52)}
NATIVE_POPULATIONS = ("Hole", "Empty", "Unresolved(Unresolved::NonFinite)", "Finite",
                      "axes", "dense", "f32", "f64", "mixed")
require = source.require
POPULATIONS = (*source.POPULATIONS, "non_dyadic", "rounded_fold", "x_nodata",
               "y_nodata", "nan_declaration", "nonfinite", "nonfinite_empty",
               "finite_and_unresolved", "one_node", "registration_adjacent", "mixed_dtype",
               "hole_and_nonfinite", "one_node_nonfinite", "nonfinite_degenerate_domain", "linear_recovery",
               "nonfinite_outer_band", "ambiguity_and_unresolved", "continuum_and_unresolved", "search", "completion")


def bits(value, dtype="f64"):
    exponent, fraction = FORMATS[dtype]
    width, bias = 1+exponent+fraction, (1 << (exponent-1))-1
    require(not isinstance(value, float) or math.isfinite(value), "encode finite values only")
    value = F(value)
    negative, value = value < 0, abs(value)
    payload = 0
    if value:
        e = value.numerator.bit_length()-value.denominator.bit_length()
        e -= value < F(2)**e
        e = max(e, 1-bias)
        units = round(value / F(2)**(e-fraction))
        if units == 1 << (fraction+1):
            units //= 2
            e += 1
        require(e <= bias, "generator IEEE overflow")
        payload = units if units < 1 << fraction else ((e+bias) << fraction)+(units-(1 << fraction))
    return f"{(int(negative) << (width-1)) | payload:0{width//4}x}"


def decode(bit_string, dtype="f64"):
    require(dtype in FORMATS, "unknown dtype")
    exponent, fraction = FORMATS[dtype]
    width = 1+exponent+fraction
    require(isinstance(bit_string, str) and len(bit_string) == width//4 and
            all(c in "0123456789abcdef" for c in bit_string), "malformed IEEE bits")
    raw = int(bit_string, 16)
    sign = -1 if raw >> (width-1) else 1
    exp, mantissa = (raw >> fraction) & ((1 << exponent)-1), raw & ((1 << fraction)-1)
    if exp == (1 << exponent)-1:
        return math.nan if mantissa else sign*math.inf
    bias = (1 << (exponent-1))-1
    return sign*F(mantissa+(1 << fraction) if exp else mantissa)*F(2)**((exp or 1)-bias-fraction)


def bracket(value):
    def at(rank):
        raw = rank ^ (1 << 63) if rank >> 63 else rank ^ ((1 << 64)-1)
        return f"{raw:016x}"
    low, high = 0x0010000000000000, 0xffefffffffffffff
    require(decode(at(low)) <= value <= decode(at(high)), "root outside finite binary64")
    while low < high:
        middle = (low+high+1)//2
        if decode(at(middle)) <= value:
            low = middle
        else:
            high = middle-1
    lower = at(low)
    return [lower, lower if decode(lower) == value else at(low+1)]


def recipes():
    records = source.cases()
    def add(name, populations, inp):
        records.append({"id": name, "populations": populations.split(), "input": inp})
    def axes(name, pops, x, y=(0, 1), target=(F(1, 2), F(1, 2)), **options):
        add(name, pops, {"xaxis": x, "yaxis": y, "target": target,
                        "options": {"shape": (max(1, len(x)-1), max(1, len(y)-1)),
                                    "band": True, **options}})
    axes("non_dyadic_affine", "non_dyadic", (0, F(1, 5)), target=(F(1, 7), F(1, 2)))
    axes("nodata_rounding", "non_dyadic x_nodata", (0, F(1, 5)),
         target=(F(1, 7), F(1, 2)), x_nodata=F(1, 5))
    axes("x_hole_edge", "x_nodata shared_edge", (0, 1, 2), target=(1, F(1, 2)), x_nodata=-999)
    add("rounded_fold", "rounded_fold", {"nodes": [(0, 0), (1, 0), (1, 0), (2, 1+F(1, 2**25))],
                                        "target": (1, F(1, 4)), "domain": source.UNIT})
    for name, nodata in (("x_hole", -999), ("y_declaration", None), ("nan_declaration", "nan")):
        axes(name, {"x_hole": "x_nodata", "y_declaration": "y_nodata",
                    "nan_declaration": "nan_declaration"}[name], (0, 1),
             x_nodata=nodata, ignored_y_nodata=0 if name == "y_declaration" else None)
    for name, special in (("nan", "nan"), ("infinity", "inf")):
        axes(name, "nonfinite", (0, 1), special=special)
    axes("nan_with_declaration", "nonfinite nan_declaration", (0, 1), special="nan", x_nodata="nan")
    axes("y_nan", "nonfinite", (0, 1), special="y_nan")
    axes("hole_and_nonfinite", "hole_and_nonfinite", (0, 1), x_nodata=-999, special="y_nan")
    axes("one_column_nan", "one_node_nonfinite", (0,), special="nan")
    axes("one_row_nan", "one_node_nonfinite", (0, 1), y=(0,), special="y_nan")
    axes("nonfinite_line", "nonfinite_degenerate_domain", (0, 1), special="nan", offset=(1, 0))
    axes("nonfinite_point", "nonfinite_degenerate_domain", (0, 1), special="nan", offset=(1, 1))
    axes("nonfinite_band", "nonfinite_outer_band", (0, 1, 2), special="remote_inf",
         offset=(F(-5, 2), 0), shape=(1, 1), target=(F(11, 4), F(1, 2)))
    axes("ambiguity_and_unresolved", "ambiguity_and_unresolved", (0, 1, 0, 3), special="remote_inf")
    axes("continuum_and_unresolved", "continuum_and_unresolved", (5, 5, 3),
         target=(5, F(1, 2)), special="remote_inf")
    axes("nonfinite_empty", "nonfinite_empty", (0, 1), special="inf", offset=(4, 0))
    axes("finite_and_unresolved", "finite_and_unresolved nonfinite", (0, 1, 2, 3), special="remote_inf")
    axes("boundary_overlap", "remote_overlap", (0, 1, 0), target=(0, F(1, 2)))
    axes("one_column", "one_node", (0,))
    axes("one_row", "one_node", (0, 1), y=(0,))
    for direction in (-math.inf, math.inf):
        adjacent = F(math.nextafter(1.0, direction))
        axes("registration_"+("below" if direction < 0 else "above"), "registration_adjacent",
             (0, 1), offset=(adjacent, 0), step=(-adjacent, adjacent), center=True, shape=(3, 3))
    for name, options in (("dense_rows", {}),
                          ("dense_lower_hole", {"x_nodata": -999, "nodata_index": 4}),
                          ("dense_lower_x_inf", {"special": "inf", "special_index": 4}),
                          ("dense_lower_y_nan", {"special": "y_nan", "special_index": 4})):
        populations = "x_nodata" if "x_nodata" in options else "nonfinite" if "special" in options else "affine"
        add(name, populations, {"x": [[0, 1, 2], [0, 1, 2]],
            "y": [[0, F(1, 4), F(1, 2)], [1, F(5, 4), F(3, 2)]],
            "target": (F(1, 2), F(1, 2)), "options": {"shape": (2, 1), **options}})
    axes("hole_empty", "x_nodata clipped_domain", (-999, 1, 2),
         x_nodata=-999, offset=(-2, 0), shape=(1, 1))
    axes("empty_uncertain_axis", "clipped_domain", (0, 1),
         offset=(0, 4), step=(F(1, 2**1074), 1))
    for name, offset, step, center in (
            ("positive_thirds", -1, 3, False), ("positive_thirds_reversed", 2, -3, False),
            ("negative_third", F(-1, 2), 3, True), ("negative_third_reversed", F(1, 2), -3, True),
            ("negative_quarter", F(-1, 4), 1, True), ("negative_quarter_reversed", F(1, 4), -1, True)):
        axes(name, "clipped_domain", (0, 1), offset=(offset, 0), step=(step, 1), center=center)
    return records+recovery.descriptors()+search.descriptors()+completion.descriptors()


def inputs():
    records = []
    original_ids = {c["id"] for c in source.cases()}
    for case in recipes():
        inp = case["input"]
        for dtype in FORMATS:
            options = deepcopy(inp.get("options", {}))
            def plane(values):
                return {"dtype": dtype, "bits": [bits(v, dtype) for v in values]}
            encoded = {"target": [bits(v) for v in inp["target"]]}
            invalid = options.pop("invalid", ())
            if "nodes" in inp:
                encoded.update(form="cell", x=plane([p[0] for p in inp["nodes"]]),
                               y=plane([p[1] for p in inp["nodes"]]), domain=[bits(v) for v in inp["domain"]])
            else:
                axes = "xaxis" in inp
                x, y = (inp["xaxis"], inp["yaxis"]) if axes else (inp["x"], inp["y"])
                encoded.update(form="axes" if axes else "dense", node_shape=[len(y), len(x) if axes else len(x[0])],
                               x=plane(x if axes else sum((list(row) for row in x), [])),
                               y=plane(y if axes else sum((list(row) for row in y), [])),
                               shape=list(options.pop("shape")), offset=[bits(v) for v in options.pop("offset", (0, 0))],
                               step=[bits(v) for v in options.pop("step", (1, 1))], center=options.pop("center", False),
                               band=options.pop("band", True), invalid=list(invalid))
                nodata = options.pop("x_nodata", None)
                encoded["x_nodata"] = "7ff8000000000000" if nodata == "nan" else bits(nodata) if nodata is not None else None
                yn = options.pop("ignored_y_nodata", None)
                encoded["ignored_y_nodata"] = bits(yn) if yn is not None else None
                if nodata == -999:
                    encoded["x"]["bits"][options.pop("nodata_index", 0)] = bits(-999, dtype)
                special = options.pop("special", None)
                if special:
                    raw = {"f32": {"nan": "7fc00000", "inf": "7f800000"},
                           "f64": {"nan": "7ff8000000000000", "inf": "7ff0000000000000"}}
                    key = "y" if special == "y_nan" else "x"
                    encoded[key]["bits"][options.pop("special_index", -1 if special == "remote_inf" else 0)] = raw[dtype][
                        "inf" if special == "remote_inf" else "nan" if special == "y_nan" else special]
                require(not options, "unknown recipe metadata")
            scope = "mathematical-only" if "nodes" in inp or invalid or not encoded["band"] else "descriptor"
            records.append({"id": case["id"]+"/"+dtype, "source": case["id"], "scope": scope,
                            "source_generator": "scripts/generate_geolocation_oracle.py" if case["id"] in original_ids
                            else "scripts/generate_geolocation_encoded.py",
                            "populations": list(case["populations"]), "input": encoded})
    mixed = deepcopy(next(c for c in records if c["id"] == "non_dyadic_affine/f32"))
    mixed.update(id="non_dyadic_affine/mixed", populations=["non_dyadic", "mixed_dtype"])
    mixed["input"]["y"] = {"dtype": "f64", "bits": [bits(0), bits(1)]}
    added = [c for c in records if c["source"].startswith("linear_")]
    searched = [c for c in records if c["source"].startswith("search_")]
    completed = [c for c in records if c["source"].startswith("completion_")]
    return [c for c in records if c not in added and c not in searched and c not in completed]+[mixed]+added+searched+completed


def registered_domain(inp, index):
    return tuple(v for k, n in enumerate(reversed(inp["node_shape"]))
                 for v in exact.clipped_axis(index[k], n, inp["center"], decode(inp["offset"][k]),
                     decode(inp["step"][k]), inp["shape"][k], inp["band"]))


def solve(inp):
    def finite(values):
        require(all(isinstance(v, F) for v in values), "nonfinite generator metadata")
        return values
    def vector(key, dtype="f64"):
        return [decode(v, dtype) for v in inp[key]]
    target = finite(vector("target"))
    require(len(target) == 2, "query shape")
    x, y = ([decode(v, inp[k]["dtype"]) for v in inp[k]["bits"]] for k in ("x", "y"))
    unresolved, holes, domains = [], [], []
    if inp["form"] == "cell":
        require(len(x) == len(y) == 4 and len(inp["domain"]) == 4, "cell shape")
        sol = exact.solve_cell(list(zip(finite(x), finite(y))), target, finite(vector("domain")))
    else:
        require(inp["form"] in ("axes", "dense"), "unknown form")
        require(all(type(n) is int and n > 0 for n in (*inp["node_shape"], *inp["shape"])) and
                len(inp["node_shape"]) == len(inp["shape"]) == 2, "integer dimensions")
        ny, nx = inp["node_shape"]
        require(len(x) == (nx if inp["form"] == "axes" else nx*ny) and
                len(y) == (ny if inp["form"] == "axes" else nx*ny), "node count")
        if inp["form"] == "axes":
            x, y = x*ny, [v for v in y for _ in range(nx)]
        x, y = [x[j*nx:(j+1)*nx] for j in range(ny)], [y[j*nx:(j+1)*nx] for j in range(ny)]
        offset, step = finite(vector("offset")), finite(vector("step"))
        require(len(offset) == len(step) == 2 and all(step) and
                type(inp["center"]) is type(inp["band"]) is bool, "registration metadata")
        nodata = decode(inp["x_nodata"]) if inp["x_nodata"] is not None else None
        invalid = set(map(tuple, inp["invalid"]))
        invalid.update((i, j) for j in range(ny) for i in range(nx) if x[j][i] == nodata)
        for j in range(ny-1):
            for i in range(nx-1):
                nodes = [(i, j), (i+1, j), (i, j+1), (i+1, j+1)]
                if any(p in invalid for p in nodes):
                    holes.append((i, j))
                    continue
                domain = registered_domain(inp, (i, j))
                domains.append({"index": (i, j), "domain": domain})
                if domain[0] > domain[1] or domain[2] > domain[3]:
                    continue
                if any(not isinstance(values[b][a], F) for a, b in nodes for values in (x, y)):
                    unresolved.append((i, j))
        if nx < 2 or ny < 2:
            sol = exact.result()
        else:
            # Every substituted node is invalidated before polynomial evaluation.
            clean_x = [[v if isinstance(v, F) else F(0) for v in row] for row in x]
            clean_y = [[v if isinstance(v, F) else F(0) for v in row] for row in y]
            nonfinite = {(i, j) for j in range(ny) for i in range(nx)
                         if not isinstance(x[j][i], F) or not isinstance(y[j][i], F)}
            sol = exact.solve_grid(clean_x, clean_y, target, inp["shape"], offset, step,
                                   inp["center"], invalid | nonfinite, inp["band"])
    out = {k: sol[k] for k in ("kind", "points", "continua")}
    out["brackets"] = [[bracket(v) for v in p] for p in out["points"]]
    out["outside_points"] = [p for p in out["points"] if inp["form"] != "cell" and
                             not (0 <= p[0] < inp["shape"][0] and 0 <= p[1] < inp["shape"][1])]
    classification = ("ambiguous" if out["continua"] or len(out["points"]) > 1 else "unresolved" if unresolved
                      else "unique" if out["points"] else "absent")
    return {"exact": out, "unresolved_cells": unresolved, "hole_cells": holes, "domains": domains,
            "classification": classification, "status_before_sampling": 3 if classification in ("ambiguous", "unresolved")
            else 1 if classification == "absent" or out["outside_points"] else None}


def verify(records, complete=True):
    require(bool(records), "empty encoded corpus")
    known = {c["id"]: c for c in inputs()}
    seen, populations, dtypes, kinds, exact_kinds = set(), Counter(), Counter(), Counter(), Counter()
    for case in records:
        require(case["id"] in known and case["id"] not in seen, "unknown/duplicate encoded case")
        seen.add(case["id"])
        populations.update(case["populations"])
        dtypes.update([case["input"]["x"]["dtype"], case["input"]["y"]["dtype"]])
    if complete:
        for name in POPULATIONS:
            require(populations[name] > 0, "empty population: "+name)
        require(set(populations) == set(POPULATIONS), "unknown population")
        require(all(dtypes[d] for d in FORMATS), "empty encoding population")
        require(seen == set(known), "missing encoded cases")
    for case in records:
        label = case["id"]
        actual, expected = solve(case["input"]), case["expected"]
        source.compare(actual["exact"], expected["exact"], label)
        for key in actual.keys()-{"exact"}:
            require(source.dump(actual[key]) == source.dump(expected[key]), label+": "+key)
        for key in ("brackets", "outside_points"):
            require(source.dump(actual["exact"][key]) == source.dump(expected["exact"][key]), label+": "+key)
        require(source.dump({k: v for k, v in case.items() if k != "expected"}) == source.dump(known[label]),
                label+": encoded input/provenance differs")
        kinds[actual["classification"]] += 1
        exact_kinds[actual["exact"]["kind"]] += 1
    if complete:
        require(all(kinds[k] for k in ("unique", "ambiguous", "absent", "unresolved")), "empty classification")
        require(all(exact_kinds[k] for k in ("finite", "absent", "continuum")), "empty exact classification")
    return {"cases": len(seen), "populations": dict(populations), "coordinate_dtypes": dict(dtypes),
            "classifications": dict(kinds), "finite_subset_kinds": dict(exact_kinds)}


def native_cells(case):
    """Yield every descriptor cell's index, exact domain and geometry outcome."""
    inp, out = case["input"], case["expected"]
    domains = {tuple(d["index"]): d["domain"] for d in out["domains"]}
    ny, nx = inp["node_shape"]
    for j in range(ny-1):
        for i in range(nx-1):
            index, domain = (i, j), domains.get((i, j))
            if domain is None:
                require(index in out["hole_cells"], "missing native cell domain")
                domain = registered_domain(inp, index)
            kind = ("Empty" if domain[0] > domain[1] or domain[2] > domain[3] else
                    "Hole" if index in out["hole_cells"] else
                    "Unresolved(Unresolved::NonFinite)" if index in out["unresolved_cells"] else "Finite")
            yield index, domain, kind


def native_projection(records):
    """Serialize verified descriptor outcomes, without a second geometry oracle."""
    verify(records)
    def array(values):
        return "["+", ".join(map(str, values))+"]"
    def raw(values):
        return array("0x"+v for v in values)
    rows, population = ["// Generated by scripts/generate_geolocation_encoded.py.",
                        "const FIXTURES: &[Fixture] = &["], Counter()
    for case in records:
        if case["scope"] != "descriptor":
            continue
        inp = case["input"]
        population["cases"] += 1
        population[inp["form"]] += 1
        population["mixed" if inp["x"]["dtype"] != inp["y"]["dtype"] else inp["x"]["dtype"]] += 1
        nx = inp["node_shape"][1]
        planes = [[struct.unpack(">f" if inp[k]["dtype"] == "f32" else ">d", bytes.fromhex(v))[0]
                   for v in inp[k]["bits"]] for k in ("x", "y")]
        cells = []
        for (i, j), domain, kind in native_cells(case):
            population[kind] += 1
            endpoints = "Some("+array(raw(bracket(v)) for v in domain)+")"
            exact_domain = "Some("+array(json.dumps(str(v)) for v in domain)+")"
            nodes = array(raw(struct.pack(">d", planes[k][a if k == 0 else b] if inp["form"] == "axes"
                        else planes[k][b*nx+a]).hex() for k in range(2))
                        for a, b in ((i, j), (i+1, j), (i, j+1), (i+1, j+1)))
            cells.append("Expected { index: "+array((i, j))+", outcome: Outcome::"+kind+
                         ", endpoints: "+endpoints+", exact: "+exact_domain+", nodes: "+nodes+" }")
        dtype = array("CoordinateType::"+inp[k]["dtype"].upper() for k in ("x", "y"))
        nodata = "None" if inp["x_nodata"] is None else "Some(0x"+inp["x_nodata"]+")"
        rows.append("Fixture { id: "+json.dumps(case["id"])+", axes: "+str(inp["form"] == "axes").lower()+
                    ", node_shape: "+array(inp["node_shape"])+", shape: "+array(inp["shape"])+
                    ", dtype: "+dtype+", raw: "+array("&"+raw(inp[k]["bits"]) for k in ("x", "y"))+
                    ", offset: "+raw(inp["offset"])+", step: "+raw(inp["step"])+", center: "+str(inp["center"]).lower()+
                    ", nodata: "+nodata+", cells: &"+array(cells)+" },")
    for name in NATIVE_POPULATIONS:
        require(population[name] > 0, "empty native population: "+name)
    rows.append("];")
    return "\n".join(rows)+"\n", dict(population)


def manifest(records, report):
    def file(path):
        return {"path": os.path.relpath(path, DEFAULT), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    data = json.loads((source.DEFAULT/"SOURCE_MANIFEST.json").read_text())
    fixture = data["fixtures"][0]
    generator = file(Path(__file__))
    fixture.update(id="geolocation-encoded-root-sets", artifact=file(DEFAULT/"cases.json"))
    fixture["source"].update(id="encoded-synthetic-bilinear-equations", file=generator)
    fixture["source"]["provenance"].update(origin="scripts/generate_geolocation_encoded.py",
        revision=generator["sha256"], description="First-party IEEE encodings of exact synthetic topology; answers recomputed from bits.")
    fixture["recipe"].update(id=fixture["id"], command=["python", "-m", "scripts.generate_geolocation_encoded"],
        options={"rounding": "nearest ties to even", "root_brackets": "exact or adjacent binary64"},
        inputs=[file(ROOT/p) for p in ("scripts/generate_geolocation_encoded.py", "scripts/geolocation_recovery.py", "scripts/geolocation_search.py", "scripts/geolocation_completion.py", "scripts/geolocation_exact.py",
            "scripts/generate_geolocation_oracle.py", "tests/data/geolocation/inputs.json",
            "tests/data/geolocation/roots.json", "tests/data/geolocation/gdal.json", "tests/data/geolocation/SOURCE_MANIFEST.json")])
    fixture["structure"].update(width=len(records), dtype="IEEE f32/f64 bits and exact rational/quadratic",
        metadata={"sample_bits_meaning": "UTF-8 code unit", "populations": report})
    fixture["oracle"].update(pixels=fixture["artifact"], options={"comparison": "exact unordered finite roots and continua",
        "nonfinite": "finite subset plus unresolved contract adjunct; no exact nonfinite roots",
        "sampling": "geometric multiplicity and half-open coverage only; sampling completion untested"})
    native = deepcopy(fixture)
    native.update(id="geolocation-native-cells", artifact=file(DEFAULT/"cells.rs"))
    native["oracle"]["pixels"] = native["artifact"]
    native["oracle"]["options"] = {"comparison": "decoded nodes, exact domains and directed endpoint brackets"}
    native["recipe"]["id"] = native["id"]
    native["recipe"]["inputs"].append(file(DEFAULT/"cases.json"))
    native["recipe"]["options"] = {"scope": "all descriptor records; mathematical-only records excluded"}
    population = native_projection(records)[1]
    native["structure"].update(width=population["cases"], dtype="Rust native cell test constants",
                               container="Rust source", organization="constant slice", interleave="Rust records")
    native["structure"]["metadata"]["native_population"] = population
    data["fixtures"].append(native)
    affine = deepcopy(native)
    affine.update(id="geolocation-native-affine", artifact=file(DEFAULT/"affine.rs"))
    affine["oracle"]["pixels"] = affine["artifact"]
    affine["oracle"]["options"] = {"comparison": "cell-local exact roots, parameter brackets and physical signs"}
    affine["recipe"]["id"] = affine["id"]
    affine["recipe"]["options"] = {"scope": "every finite descriptor cell with exact D=0 and nonzero determinant"}
    population = affine_projection(records)[1]
    affine["structure"].update(width=population["cells"])
    affine["structure"]["metadata"]["native_population"] = population
    data["fixtures"].append(affine)
    witnesses = deepcopy(affine)
    witnesses.update(id="geolocation-affine-rounding-witnesses", artifact=file(DEFAULT/"affine_witnesses.rs"))
    witnesses["oracle"]["pixels"] = witnesses["artifact"]
    witnesses["oracle"]["options"] = {"comparison": "Fraction roots and directed bounds for inexact certificate sums"}
    witnesses["source"]["id"] = "analytical-affine-product-equations"
    witnesses["recipe"].update(id=witnesses["id"], options={"scope": "analytical inexact-product witnesses"},
        inputs=[file(ROOT/"scripts"/p) for p in ("generate_geolocation_encoded.py", "geolocation_recovery.py", "geolocation_exact.py",
                                               "generate_geolocation_oracle.py")])
    population = rounding_projection()[1]
    witnesses["structure"].update(width=population["cases"])
    witnesses["structure"]["metadata"]["native_population"] = population
    data["fixtures"].append(witnesses)
    quadratic = deepcopy(witnesses)
    quadratic.update(id="geolocation-quadratic-arithmetic", artifact=file(DEFAULT/"quadratic.rs"))
    quadratic["oracle"]["pixels"] = quadratic["artifact"]
    quadratic["oracle"]["options"] = {"comparison": "exact algebraic branches; declared relative parameter bounds"}
    quadratic["source"]["id"] = "mathematical-only-encoded-quadratics"
    quadratic["recipe"].update(id=quadratic["id"], options={"scope": "mathematical-only arithmetic; no descriptor qualification"})
    quadratic["recipe"]["inputs"].append(file(ROOT/"scripts/generate_geolocation_numeric.py"))
    population = quadratic_projection()[1]
    quadratic["structure"].update(width=sum(population[k] for k in ("Zero", "Constant", "Linear", "Repeated", "Absent", "Distinct")))
    quadratic["structure"]["metadata"] = {"sample_bits_meaning": "UTF-8 code unit",
        "scope": "mathematical-only quadratic arithmetic", "native_population": population}
    data["fixtures"].append(quadratic)
    linear = deepcopy(quadratic)
    linear.update(id="geolocation-quadratic-linear-forms", artifact=file(DEFAULT/"linear.rs"))
    linear["oracle"]["pixels"] = linear["artifact"]
    linear["oracle"]["options"] = {"comparison": "exact Fraction/quadratic-field linear signs at identified roots"}
    linear["oracle"]["producer"]["name"] = "independent exact quadratic-field linear forms"
    linear["source"]["id"] = "mathematical-only-encoded-linear-forms"
    linear["source"]["provenance"]["description"] = "Encoded quadratic branches and linear-form summands; signs recomputed from bits."
    linear["recipe"].update(id=linear["id"], options={"scope": "mathematical-only coefficient shapes; no recovered point"})
    population = linear_projection()[1]
    linear["structure"].update(width=population["cases"], dtype="Rust exact linear-form test constants")
    linear["structure"]["metadata"] = {"sample_bits_meaning": "UTF-8 code unit",
        "scope": "mathematical-only quadratic linear forms", "native_population": population}
    data["fixtures"].append(linear)
    recovered = deepcopy(linear)
    recovered.update(id="geolocation-cell-recovery", artifact=file(DEFAULT/"recovery.rs"))
    recovered["oracle"]["pixels"] = recovered["artifact"]
    recovered["oracle"]["options"] = {"comparison": "exact original equations, closed membership and separate branches"}
    recovered["oracle"]["producer"]["name"] = "independent exact cell inverse equations"
    recovered["source"]["id"] = "encoded-cell-recovery-equations"
    recovered["source"]["provenance"]["description"] = "Encoded cell equations, parameter domains and exact physical registrations."
    recovered["recipe"].update(id=recovered["id"], options={"scope": "mathematical cells and eligible descriptor cells"})
    recovered["recipe"]["inputs"].append(file(DEFAULT/"cases.json"))
    population = recovery.projection(sys.modules[__name__], records)[1]
    recovered["structure"].update(width=population["cases"], dtype="Rust exact cell recovery constants")
    recovered["structure"]["metadata"] = {"sample_bits_meaning": "UTF-8 code unit", "native_population": population}
    data["fixtures"].append(recovered)
    bounds = deepcopy(native)
    bounds.update(id="geolocation-native-bounds", artifact=file(DEFAULT/"bounds.rs"))
    bounds["oracle"]["pixels"] = bounds["artifact"]
    helper = file(ROOT/"scripts/geolocation_bounds.py")
    bounds["source"].update(id="encoded-bilinear-rectangle-extrema", file=helper)
    bounds["source"]["provenance"].update(origin="scripts/geolocation_bounds.py", revision=helper["sha256"],
        description="First-party decoded-bit Fraction rectangle extrema and private numerical models.")
    bounds["oracle"]["producer"] = {"name": "independent Fraction bilinear rectangle extrema", "version": "1"}
    bounds["oracle"]["options"] = {"comparison": "directed extrema of exact clipped and outward parameter rectangles"}
    bounds["recipe"]["id"] = bounds["id"]
    bounds["recipe"]["inputs"].append(helper)
    bounds["recipe"]["tool"] = {"name": "Python stdlib Fraction", "version": "1"}
    bounds["recipe"]["options"] = {"scope": "all descriptor cells and private numeric models; mathematical-only records excluded"}
    population = geolocation_bounds.projection(records, sys.modules[__name__])[1]
    width = sum(population[k] for k in ("Finite", "Empty", "Hole", "Unresolved(Unresolved::NonFinite)"))
    width += sum(v for k, v in population.items() if k.startswith("model_"))
    bounds["structure"].update(width=width, dtype="Rust bounds and private numeric-model test constants",
                               metadata={"bounds_population": population})
    data["fixtures"].append(bounds)
    searched = deepcopy(native)
    searched.update(id="geolocation-complete-search", artifact=file(DEFAULT/"search.rs"))
    searched["oracle"]["pixels"] = searched["artifact"]
    searched["oracle"]["options"] = {"comparison": "exact finite-query root sets, separate continuum capability gaps and nonfinite-query preconditions"}
    helper = file(ROOT/"scripts/geolocation_search.py")
    searched["source"].update(id="encoded-complete-search-equations", file=helper)
    searched["source"]["provenance"].update(origin="scripts/geolocation_search.py", revision=helper["sha256"],
        description="First-party lattice inputs with Fraction/quadratic-field root sets from decoded bits.")
    searched["recipe"].update(id=searched["id"], options={"scope": "every admitted descriptor; continuum gaps separate; nonfinite query controls use the model domain precondition"})
    population = search.projection(records, sys.modules[__name__])[1]
    searched["structure"].update(width=population["descriptors"],
        dtype="Rust complete search constants", metadata={"search_population": population})
    data["fixtures"].append(searched)
    completed = deepcopy(searched)
    completed.update(id="geolocation-completion", artifact=file(DEFAULT/"completion.rs"))
    completed["oracle"]["pixels"] = completed["artifact"]
    completed["oracle"]["options"] = {"comparison": "exact source roots, effective footprints and fixed RN64/RN32 sampler intervals"}
    helper = file(ROOT/"scripts/geolocation_completion.py")
    completed["source"].update(id="encoded-completion-equations", file=helper)
    completed["source"]["provenance"].update(origin="scripts/geolocation_completion.py", revision=helper["sha256"], description="Decoded Fraction/quadratic-field roots and IEEE node-by-node sampler intervals.")
    completed["recipe"].update(id=completed["id"], options={"scope": "all descriptors; explicit required completion witnesses; separate full-u64 arithmetic controls"})
    population = completion.projection(records, sys.modules[__name__])[1]
    completed["structure"].update(width=population["descriptors"], dtype="Rust completion constants", metadata={"completion_population": population})
    data["fixtures"].append(completed)
    return data


def affine_cells(records):
    """Select exact finite nonsingular affine cells; solve each with its identity."""
    for case in records:
        if case["scope"] != "descriptor":
            continue
        inp = case["input"]
        planes = [[decode(v, inp[k]["dtype"]) for v in inp[k]["bits"]] for k in ("x", "y")]
        nx = inp["node_shape"][1]
        for (i, j), domain, kind in native_cells(case):
            if kind != "Finite":
                continue
            nodes = [tuple(planes[k][a if k == 0 else b] if inp["form"] == "axes" else planes[k][b*nx+a]
                           for k in range(2)) for a, b in ((i, j), (i+1, j), (i, j+1), (i+1, j+1))]
            _, b, c, d = exact.coefficients(nodes)
            determinant = exact.cross(b, c)
            if any(d) or not determinant:
                continue
            solution = exact.solve_cell(nodes, [decode(v) for v in inp["target"]], domain)
            require(not solution["continua"] and len(solution["points"]) <= 1, "affine isolated oracle")
            yield case, (i, j), determinant, solution["points"]


def affine_brackets(root, determinant):
    """Tight exact-root brackets and directed bounds for rounded N/det intervals."""
    denominator = [decode(v) for v in bracket(abs(determinant))]
    bounds = []
    for value in root:
        numerator = [decode(v) for v in bracket(value.a*abs(determinant))]
        quotients = [n/d for n in numerator for d in denominator]
        bounds.append([bracket(min(quotients))[0], bracket(max(quotients))[1]])
    return [bracket(v) for v in root], bounds


def affine_projection(records):
    """Project independent cell roots and an exact directed quotient error bound."""
    verify(records)
    def array(values):
        return "["+", ".join(map(str, values))+"]"
    def raw(values):
        return array("0x"+v for v in values)
    rows = ["// Generated by scripts/generate_geolocation_encoded.py.", "const AFFINE: &[AffineFixture] = &["]
    population = Counter()
    for case, index, determinant, points in affine_cells(records):
        inp = case["input"]
        kind = "finite" if points else "absent"
        dtype = "mixed" if inp["x"]["dtype"] != inp["y"]["dtype"] else inp["x"]["dtype"]
        underflow = any(0 < abs(decode(q)) < F(2)**-1022 for q in inp["target"])
        population.update(["cells", kind, "underflow" if underflow else "completed/"+kind])
        if not underflow:
            population.update([inp["form"]+"/"+kind, dtype+"/"+kind])
        tight = enclosure = physical = "None"
        if points:
            root = points[0]
            require(all(not v.b for v in root), "affine rational roots")
            tight_brackets, bounds = affine_brackets(root, determinant)
            tight = "Some("+array(raw(v) for v in tight_brackets)+")"
            enclosure = "Some("+array(raw(v) for v in bounds)+")"
            source_point = [decode(inp["offset"][k])+decode(inp["step"][k])*(index[k]+
                            (F(1, 2) if inp["center"] else 0)+root[k]) for k in range(2)]
            physical = "Some("+array("Ordering::"+{ -1: "Less", 0: "Equal", 1: "Greater" }[exact.sign(p-edge)]
                         for k, p in enumerate(source_point) for edge in (0, inp["shape"][k]))+")"
        rows.append("AffineFixture { id: "+json.dumps(case["id"])+", index: "+array(index)+
                    ", query: "+raw(inp["target"])+", tight: "+tight+", enclosure: "+enclosure+
                    ", physical: "+physical+", underflow: "+str(underflow).lower()+" },")
    for name in ("completed/finite", "completed/absent", "mixed/finite", *(d+"/"+k for d in ("f32", "f64", "axes", "dense")
                                                    for k in ("finite", "absent"))):
        require(population[name] > 0, "empty affine population: "+name)
    return "\n".join([*rows, "];"])+"\n", dict(population)


def rounding_witnesses():
    b, c, qx, qy = map(decode, ("3ff0f8abeadf8e85", "3ff9f08ab641c45e",
                               "3fc4015a24f3f496", "3fe9f08ab641c45e"))
    records = []
    for transposed in (False, True):
        for reflected in (False, True):
            nodes, query = [(F(0), F(0)), (b, F(0)), (F(0), c), (b, c)], (qx, qy)
            if transposed:
                nodes[1], nodes[2] = nodes[2], nodes[1]
            if reflected:
                nodes, query = [(-x, y) for x, y in nodes], (-query[0], query[1])
            records.append({"id": f"products-{int(transposed)}-{int(reflected)}",
                            "nodes": [[bits(v) for v in p] for p in nodes], "query": [bits(v) for v in query]})
    return records


def rounding_projection(records=None):
    def raw(values):
        return "["+", ".join(raw(v) if isinstance(v, (list, tuple)) else "0x"+v for v in values)+"]"
    known = {c["id"]: c for c in rounding_witnesses()}
    records = list(known.values()) if records is None else records
    require(bool(records), "empty rounding witnesses")
    rows, seen, population = [], set(), Counter()
    for case in records:
        name = case["id"]
        require(name in known and name not in seen, "unknown/duplicate rounding witness")
        require(case == known[name], "rounding witness input differs")
        seen.add(name)
        nodes = [[decode(v) for v in p] for p in case["nodes"]]
        query = [decode(v) for v in case["query"]]
        _, b, c, d = exact.coefficients(nodes)
        determinant = exact.cross(b, c)
        require(not any(d) and determinant != 0, "nonsingular affine witness required")
        roots = exact.solve_cell(nodes, query, (0, 2, 0, 2))["points"]
        require(len(roots) == 1 and all(not v.b for v in roots[0]), "isolated rational witness required")
        root = roots[0]
        tight, outer = affine_brackets(root, determinant)
        components = [v.a*abs(determinant) for v in root]+[abs(determinant)]
        rounded = [[decode(v) for v in bracket(n)] for n in components]
        population.update(["cases", "negative_det" if determinant < 0 else "positive_det"])
        population.update("inexact_"+k for k, (lo, hi) in zip(("nu", "nv", "det"), rounded) if lo != hi)
        for k, value in enumerate(root):
            collapsed = bracket(rounded[k][0]/rounded[2][0])
            if not decode(collapsed[0]) <= value <= decode(collapsed[1]):
                population["lower_miss_"+str(k)] += 1
        rows.append("RoundingFixture { id: "+json.dumps(name)+", nodes: "+raw(case["nodes"])+
                    ", query: "+raw(case["query"])+", tight: "+raw(tight)+", enclosure: "+raw(outer)+" },")
    require(seen == set(known), "missing rounding witnesses")
    for name in ("positive_det", "negative_det", "inexact_nu", "inexact_nv", "inexact_det", "lower_miss_0", "lower_miss_1"):
        require(population[name] > 0, "empty rounding population: "+name)
    return "\n".join(["// Generated by scripts/generate_geolocation_encoded.py.",
                      "const ROUNDING: &[RoundingFixture] = &[", *rows, "];"])+"\n", dict(population)


def quadratic_witnesses():
    """Mathematical-only encoded arithmetic; no descriptor eligibility claim."""
    from scripts import generate_geolocation_numeric as numeric
    records = []
    for case in inputs():
        inp = case["input"]
        if inp["form"] == "cell":
            records.append({"id": case["id"], "nodes": [[bits(decode(inp[k]["bits"][i], inp[k]["dtype"]))
                            for k in ("x", "y")] for i in range(4)], "query": inp["target"], "exhaust": False})
    seen = set()
    for kind, values, _ in numeric.exactness_cases():
        if kind != "cell":
            continue
        exact_values = numeric.predicates(kind, values)
        rounded = numeric.predicates(kind, values, float)
        a, b, c = map(float, exact_values[:3])
        differences = {(i, exact.sign(v)) for i, (v, r) in enumerate(zip(exact_values, rounded))
                       if exact.sign(v) != exact.sign(r)}
        if exact.sign(exact_values[3]) != exact.sign(b*b-4*a*c):
            differences.add((4, exact.sign(exact_values[3])))
        if differences-seen:
            seen.update(differences)
            records.append({"id": "cancellation-"+str(len(records)),
                            "nodes": [[bits(v) for v in values[i:i+2]] for i in range(0, 8, 2)],
                            "query": [bits(v) for v in values[8:]], "exhaust": False})
    for scale, reflect, product in ((F(2)**100, 1, F(1, 8)), (F(2)**-100, -1, F(3, 16)),
                                    (F(1), -1, F(1, 8)), (F(1), 1, F(2)**-250)):
        records.append({"id": "scaled-"+str(len(records)),
                        "nodes": [[bits(x*scale*reflect), bits(y*scale)] for x, y in source.FOLD],
                        "query": [bits(scale*reflect), bits(product*scale)], "exhaust": product == F(2)**-250})
    records.append({"id": "constant-eliminant", "nodes": [[bits(v) for v in p] for p in
                    ((0, 0), (0, 0), (0, 1), (0, 1))], "query": [bits(1), bits(0)], "exhaust": False})
    epsilon = F(2)**-100
    records.append({"id": "overlapping-brackets", "nodes": [[bits(v) for v in p] for p in
                    ((0, 0), (0, -1), (F(-1, 2), epsilon), (F(1, 2), -1))],
                    "query": [bits(epsilon), bits(F(-1, 2))], "exhaust": False})
    for name, query in (("cauchy-addend", (F(1, 4), 0)), ("cauchy-constant", (12, -1))):
        records.append({"id": name, "nodes": [[bits(v) for v in p] for p in
                        ((0, 0), (0, -1), (0, 1), (1, 0))],
                        "query": list(map(bits, query)), "exhaust": False})
    records.append({"id": "refinement-overflow", "nodes": [[bits(v) for v in p] for p in
                    ((0, 0), (1, 0), (1, 0), (2, F(2)**-500))],
                    "query": [bits(0), bits(-F(2)**500)], "exhaust": False, "refinement_failure": "Overflow"})
    return records


def quadratic_projection(records=None):
    """Fraction/quadratic-field answers recomputed from actual input bits."""
    known = {c["id"]: c for c in quadratic_witnesses()}
    records = list(known.values()) if records is None else records
    require(bool(records), "empty quadratic witnesses")
    def raw(values):
        return "["+", ".join(raw(v) if isinstance(v, (list, tuple)) else "0x"+v for v in values)+"]"
    rows, failures, seen, population = [], [], set(), Counter()
    for case in records:
        name = case["id"]
        require(name in known and name not in seen, "unknown/duplicate quadratic witness")
        require(case == known[name], "quadratic witness input differs")
        seen.add(name)
        co = exact.coefficients([[decode(v) for v in p] for p in case["nodes"]])
        a, b, c = [-v for v in exact.polys(co, list(map(decode, case["query"])))[0]]
        disc = b*b-4*a*c
        kind = ("Linear" if b else "Constant" if c else "Zero") if not a else (
                "Absent" if disc < 0 else "Repeated" if disc == 0 else "Distinct")
        roots = sorted(exact.quadratic((a, b, c))) if kind == "Distinct" else []
        tight, bounds, probes = [], [], []
        for root in roots:
            tight.append(bracket(root))
            low, high = map(decode, tight[-1])
            # Declared error bound is 2^-32 * max(1, |binary64 root bracket|).
            error = max(F(1), abs(low), abs(high))*F(2)**-32
            bounds.append([bracket(low-error)[0], bracket(high+error)[1]])
        edges = sorted({F(0), F(1, 2), F(1), *(decode(v) for pair in tight for v in pair)})
        for edge in edges if roots else []:
            probes.append("("+"0x"+bits(edge)+", ["+", ".join("Ordering::"+{-1:"Less",0:"Equal",1:"Greater"}[
                          exact.sign(root-edge)] for root in roots)+"])")
        population.update([kind, "positive_a" if a > 0 else "negative_a" if a < 0 else "degenerate"])
        population["irrational" if any(r.b for r in roots) else "rational"] += bool(roots)
        population["exhausted_work"] += case["exhaust"]
        population["touching_brackets"] += bool(roots and decode(tight[0][1]) >= decode(tight[1][0]))
        population["opposite_sign_roots"] += bool(roots and roots[0] < 0 < roots[1])
        population["distinct_negative_a"] += bool(roots and a < 0)
        if case.get("refinement_failure"):
            radius = 1+max(abs(b/a), abs(c/a))
            require(b == 0 and a > 0 > c and a*(radius/2)**2 > F(2)**1024,
                    "refinement overflow witness must exceed finite Horner range")
            failures.append("("+json.dumps(name)+", Unresolved::"+case["refinement_failure"]+")")
            population["refinement_failure"] += 1
        rows.append("QuadraticFixture { id: "+json.dumps(name)+", nodes: "+raw(case["nodes"])+
                    ", query: "+raw(case["query"])+", kind: "+json.dumps(kind)+", tight: &"+raw(tight)+
                    ", bounds: &"+raw(bounds)+", probes: &["+", ".join(probes)+"], exhaust: "+str(case["exhaust"]).lower()+" },")
    require(seen == set(known), "missing quadratic witnesses")
    for tag in ("Zero", "Constant", "Linear", "Repeated", "Absent", "Distinct", "positive_a", "negative_a",
                "rational", "irrational", "exhausted_work", "touching_brackets", "opposite_sign_roots",
                "distinct_negative_a", "refinement_failure"):
        require(population[tag] > 0, "empty quadratic population: "+tag)
    return "\n".join(["// Generated by scripts/generate_geolocation_encoded.py.",
                        "const QUADRATIC: &[QuadraticFixture] = &[", *rows, "];",
                        "const REFINEMENT_FAILURES: &[(&str, Unresolved)] = &["+", ".join(failures)+"];"])+"\n", dict(population)



def linear_witnesses():
    """Mathematical-only linear forms; physical shapes do not assert membership."""
    selected = {"two_roots/f64", "irrational_eighth/f64", "overlapping-brackets",
                "cauchy-constant"}
    bases = [c for c in quadratic_witnesses() if c["id"] in selected or c["exhaust"]]
    bases.append({"id": "rational-third", "nodes": [[bits(v) for v in p] for p in
                  ((0, 0), (1, 1), (0, 1), (4, 2))], "query": [bits(0), bits(0)]})
    records = []
    def add(base, shape, alpha, beta, **data):
        records.append({"id": base["id"]+"/"+shape+"/"+str(len(records)),
                        "nodes": base["nodes"], "query": base["query"], "shape": shape,
                        "alpha": alpha, "beta": beta, **data})
    for base in bases:
        co = exact.coefficients([[decode(v) for v in p] for p in base["nodes"]])
        e, b, c, d = co
        e = exact.sub(e, list(map(decode, base["query"])))
        for alpha, beta in (([], []), ([bits(1)], []), ([bits(-1)], []),
                            ([], [bits(1)]), ([], [bits(-1)]),
                            ([bits(1)], [bits(3)]), ([bits(-1)], [bits(-3)]),
                            ([bits(-1)], [bits(3)]), ([bits(1)], [bits(-3)]),
                            ([bits(-F(1, 2)), bits(-F(2)**-100)], [bits(1)]),
                            ([bits(F(1, 2)), bits(F(2)**-100)], [bits(-1)])):
            add(base, "raw", alpha, beta)
        for k in range(2):
            add(base, "denominator", terms(c[k]), terms(d[k]), coordinate=k)
            for edge in (F(-1, 2), F(1, 4), F(3, 4), F(3, 2)):
                add(base, "parameter", terms(-e[k]-edge*c[k]), terms(-b[k]-edge*d[k]),
                    coordinate=k, edge=bits(edge))
            for step, index, offset in ((F(1), 2**64-2, F(1, 4)), (F(-1), 0, F(2)**64)):
                edge = 2**64-1
                g = offset+step*(index+F(1, 2))-edge
                add(base, "physical", terms(g*c[k]-step*e[k]), terms(g*d[k]-step*b[k]),
                    coordinate=k, offset=bits(offset), step=bits(step), index=index,
                    center=True, edge=edge)
                add(base, "source_parameter", terms(g), terms(step), offset=bits(offset),
                    step=bits(step), index=index, center=True, edge=edge)
    base = {"id": "geographic-decimal", "nodes": [[bits(F(v)) for v in pair] for pair in (
        ("-121.99999999894864", "37.000068376130514"), ("-121.99843083156173", "37.004097886022535"),
        ("-121.99953601660808", "37.0020740794321"), ("-121.99304107103248", "37.0002286174242"))],
        "query": [bits(F("-121.993769930712")), bits(F("37.00979497106777"))]}
    co = exact.coefficients([[decode(v) for v in p] for p in base["nodes"]])
    e, b, c, d = co
    e = exact.sub(e, list(map(decode, base["query"])))
    for step in (decode(bits(F("0.23456789012345678"))), -decode(bits(F("0.23456789012345678")))):
        offset, index, edge = decode(bits(F("1.2345678901234567e-60"))), 2**64-11, 2**64-1
        g = offset+step*(index+F(1, 2))-edge
        for k in range(2):
            add(base, "physical", terms(g*c[k]-step*e[k]), terms(g*d[k]-step*b[k]), coordinate=k,
                offset=bits(offset), step=bits(step), index=index, center=True, edge=edge)
        add(base, "source_parameter", terms(g), terms(step), offset=bits(offset), step=bits(step),
            index=index, center=True, edge=edge)
    return records


def terms(value):
    """Decompose a dyadic Fraction into encoded summands without losing bits."""
    out = []
    while value:
        term = bits(value)
        require(decode(term) != 0, "linear summand underflow")
        out.append(term)
        value -= decode(term)
    return out


LINEAR_POPULATIONS = ("raw", "denominator", "parameter", "physical", "source_parameter", "rational", "irrational",
                      "zero_alpha", "zero_beta", "both_zero", "positive_beta", "negative_beta",
                      "equal", "less", "greater", "nonzero_denominator", "signed_step", "u64_edge",
                      "cancellation", "nonbinary_equality", "coefficient_rounding_loss", "wide_geographic_form")


def linear_facts(case):
    co = exact.coefficients([[decode(v) for v in p] for p in case["nodes"]])
    roots = sorted(exact.quadratic(exact.polys(co, list(map(decode, case["query"])))[0]))
    require(len(roots) == 2 and roots[0] != roots[1], "distinct linear witness roots")
    alpha, beta = (sum(map(decode, case[k]), F(0)) for k in ("alpha", "beta"))
    signs = [exact.sign(alpha+beta*r) for r in roots]
    rounded = [(decode(v), beta) for v in bracket(alpha)]+[(alpha, decode(v)) for v in bracket(beta)]
    loss = any(exact.sign(a+b*r) != signs[k] for a, b in rounded for k, r in enumerate(roots))
    geographic = all(-180 < decode(p[0]) < 180 and -90 < decode(p[1]) < 90 for p in case["nodes"])
    wide = (case["shape"] == "physical" and geographic and case["index"] > 2**53 and case["edge"] > 2**53
            and decode(case["offset"]).denominator > 1 and decode(case["step"]).denominator > 1
            and min(abs(v).numerator.bit_length() for v in (alpha, beta)) > 200)
    tags = {"cases", case["shape"], "irrational" if any(r.b for r in roots) else "rational"}
    for tag, condition in (("coefficient_rounding_loss", loss), ("wide_geographic_form", wide), ("zero_alpha", not alpha), ("zero_beta", not beta),
        ("both_zero", not alpha and not beta), ("positive_beta", beta > 0), ("negative_beta", beta < 0),
        ("equal", 0 in signs), ("less", -1 in signs), ("greater", 1 in signs),
        ("cancellation", len(case["alpha"]) > 1),
        ("nonbinary_equality", beta and 0 in signs and decode(bracket(-alpha/beta)[0]) != -alpha/beta),
        ("nonzero_denominator", case["shape"] == "denominator" and all(signs)),
        ("signed_step", case["shape"] in ("physical", "source_parameter") and decode(case["step"]) < 0),
        ("u64_edge", case["shape"] in ("physical", "source_parameter") and case["edge"] > 2**53)):
        if condition:
            tags.add(tag)
    return signs, tags


def linear_failures():
    """Encoded witnesses with exact arithmetic range/grid obligations."""
    nodes = [[bits(v) for v in p] for p in source.FOLD]
    query = [bits(1), bits(F(3, 16))]
    a, b, c = exact.polys(exact.coefficients([[decode(v) for v in p] for p in nodes]), list(map(decode, query)))[0]
    if a < 0:
        a, b, c = -a, -b, -c
    require((a, b, c) == (1, -1, F(3, 16)), "failure polynomial")
    records = []
    for site, alpha, beta in (("bb", F(1), F(3, 2)*F(2)**-1022),
            ("derivative", -F(2)**1022, -F(2)**1023), ("left", F(2)**600, F(1)),
            ("value", F("0.6")*F(2)**511, F("3.58")*F(2)**511)):
        aa, bb = bits(alpha), bits(beta)
        alpha, beta = decode(aa), decode(bb)
        derivative, left, right = b*beta-2*a*alpha, (a*alpha-b*beta)*alpha, c*beta*beta
        limit = F(2)**1024
        if site == "bb":
            require(beta/F(2)**-1023 == 3 and b == -1, "product grid below normal residual")
        elif site == "derivative":
            require(abs(b*beta-a*alpha) < limit <= abs(derivative), "derivative overflow range")
        elif site == "left":
            require(abs(derivative) < limit <= abs(left), "left overflow range")
        else:
            require(max(abs(derivative), abs(left), abs(right)) < limit <= abs(left+right), "sum overflow range")
        records.append({"id": site, "nodes": nodes, "query": query, "alpha": aa, "beta": bb,
                        "reason": "Underflow" if site == "bb" else "Overflow"})
    return records


def linear_failure_projection(records=None):
    known = {c["id"]: c for c in linear_failures()}
    records = list(known.values()) if records is None else records
    require(bool(records), "empty linear failures")
    rows, seen = [], set()
    for case in records:
        name = case["id"]
        require(name in known and name not in seen, "unknown/duplicate linear failure")
        require(case == known[name], "linear failure input differs")
        seen.add(name)
        raw = lambda values: "["+", ".join("0x"+v for v in values)+"]"
        rows.append("LinearFailure { id: "+json.dumps(name)+", nodes: ["+", ".join(raw(p) for p in case["nodes"])+
            "], query: "+raw(case["query"])+", alpha: 0x"+case["alpha"]+", beta: 0x"+case["beta"]+
            ", reason: Unresolved::"+case["reason"]+" },")
    require(seen == set(known), "missing linear failures")
    return "\n".join(["const LINEAR_FAILURES: &[LinearFailure] = &[", *rows, "];"])+"\n"


def linear_projection(records=None):
    """Signs from encoded summands in an exact Fraction/quadratic field."""
    known = {c["id"]: c for c in linear_witnesses()}
    records = list(known.values()) if records is None else records
    require(bool(records), "empty linear witnesses")
    def raw(values):
        return "["+", ".join(raw(v) if isinstance(v, (list, tuple)) else "0x"+v for v in values)+"]"
    rows, seen, population = [], set(), Counter()
    for case in records:
        name = case["id"]
        require(name in known and name not in seen, "unknown/duplicate linear witness")
        require(case == known[name], "linear witness input differs")
        seen.add(name)
        signs, tags = linear_facts(case)
        population.update(tags)
        shape, k = case["shape"], case.get("coordinate", 0)
        form = "Form::Raw"
        if shape == "denominator":
            form = f"Form::Denominator({k})"
        elif shape == "parameter":
            form = f"Form::Parameter({k}, 0x{case['edge']})"
        elif shape in ("physical", "source_parameter"):
            constructor = f"Physical({k}, " if shape == "physical" else "Source("
            form = (f"Form::{constructor}SourceAxis {{ offset: f64::from_bits(0x{case['offset']}), "
                    f"step: f64::from_bits(0x{case['step']}), index: {case['index']}, "
                    f"center: true, extent: {case['edge']} }}, {case['edge']})")
        rows.append("LinearFixture { id: "+json.dumps(name)+", nodes: "+raw(case["nodes"])+
            ", query: "+raw(case["query"])+", alpha: &"+raw(case["alpha"])+", beta: &"+raw(case["beta"])+
            ", form: "+form+", expected: ["+", ".join("Ordering::"+{-1:"Less",0:"Equal",1:"Greater"}[v]
            for v in signs)+"] },")
    for tag in LINEAR_POPULATIONS:
        require(population[tag] > 0, "empty linear population: "+tag)
    require(seen == set(known), "missing linear witnesses")
    population["typed_failure_cases"] = len(linear_failures())
    return "\n".join(["// Generated by scripts/generate_geolocation_encoded.py.",
                       "const LINEAR_FORMS: &[LinearFixture] = &[", *rows, "];"])+"\n"+linear_failure_projection(), dict(population)


def run(check=False):
    records = inputs()
    for case in records:
        case["expected"] = solve(case["input"])
    if not check:
        DEFAULT.mkdir(parents=True, exist_ok=True)
        (DEFAULT/"cases.json").write_text(source.dump(records))
    stored = source.load(DEFAULT/"cases.json")
    report = verify(stored)
    require((DEFAULT/"cases.json").read_text() == source.dump(records), "encoded regeneration differs")
    def project(name, label, projection):
        text = RUST_HEADER + projection
        if check:
            require((DEFAULT/name).read_text() == text, label + " projection differs")
        else:
            (DEFAULT/name).write_text(text)

    project("cells.rs", "native", native_projection(stored)[0])
    project("affine.rs", "affine", affine_projection(stored)[0])
    project("affine_witnesses.rs", "rounding", rounding_projection()[0])
    project("quadratic.rs", "quadratic", quadratic_projection()[0])
    project("linear.rs", "linear", linear_projection()[0])
    project("recovery.rs", "recovery", recovery.projection(sys.modules[__name__], stored)[0])
    project("bounds.rs", "bounds", geolocation_bounds.projection(stored, sys.modules[__name__])[0])
    project("search.rs", "search", search.projection(stored, sys.modules[__name__])[0])
    project("completion.rs", "completion", completion.projection(stored, sys.modules[__name__])[0])
    expected_manifest = source.dump(manifest(records, report))
    if check:
        require((DEFAULT/"manifest.json").read_text() == expected_manifest, "encoded manifest differs")
    else:
        (DEFAULT/"manifest.json").write_text(expected_manifest)
    source.verify_manifest(DEFAULT/"manifest.json", repository_root=ROOT.parent)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    print(json.dumps(run(parser.parse_args().check), sort_keys=True))
