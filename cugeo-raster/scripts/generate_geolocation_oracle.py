# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check exact synthetic inverse metadata; no production solver import."""

import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path

from scripts import geolocation_exact as exact
from scripts.fixture_manifest import verify_manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tests/data/geolocation"
POPULATIONS = (
    "affine", "fold", "irrational", "absence", "rank_one", "constant",
    "flat_axis", "shared_edge", "hole", "remote_overlap", "outer_band",
    "clipped_domain", "dense_curve", "band_limits",
    "corner_lower_band", "corner_upper_band", "center_lower_band", "center_upper_band",
    "interior_lower_band", "interior_upper_band",
)
UNIT = (0, 1, 0, 1)
IDENTITY = ((0, 0), (1, 0), (0, 1), (1, 1))
FOLD = ((0, 0), (1, 0), (1, 0), (2, 1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rectangle(domain):
    return {"type": "rectangle", "domain": domain}


def curve(coefficients, domain=UNIT, excluded_points=()):
    out = {"type": "scalar_curve", "coefficients": coefficients, "domain": domain}
    if excluded_points:
        out["excluded_points"] = excluded_points
    return out


def cases():
    records = []

    def add(name, populations, inp, points=(), continua=(), outside=(), gdal=False):
        records.append({"id": name, "populations": populations.split(), "input": inp,
                        "expected": {"kind": "continuum" if continua else
                                     "finite" if points else "absent",
                                     "points": points, "continua": continua,
                                     "outside_points": outside}, "gdal": gdal})

    def cell(name, pops, nodes, target, points=(), continua=(), domain=UNIT):
        add(name, pops, {"nodes": nodes, "target": target, "domain": domain}, points, continua)

    def grid(name, pops, xa, ya, target, points=(), continua=(), outside=(), **options):
        shape = options.pop("shape", (len(xa)-1, len(ya)-1))
        gdal = options.pop("gdal", False)
        add(name, pops, {"xaxis": xa, "yaxis": ya, "target": target,
                        "options": {"shape": shape, "band": False, **options}},
            points, continua, outside, gdal)

    cell("affine_identity", "affine", IDENTITY, (F(1, 4), F(3, 4)), [(F(1, 4), F(3, 4))])
    cell("affine_reflection", "affine", [(8, 4), (6, 4), (9, 1), (7, 1)],
         (F(31, 4), F(7, 4)), [(F(1, 2), F(3, 4))])
    cell("two_roots", "fold", FOLD, (1, F(3, 16)), [(F(1, 4), F(3, 4)), (F(3, 4), F(1, 4))])
    cell("double_root", "fold", FOLD, (1, F(1, 4)), [(F(1, 2), F(1, 2))])
    # Sum/product identities give both branches independently of elimination.
    for name, product in (("eighth", F(1, 8)), ("near_fold", F(1, 4)-F(1, 2**55)), ("three_32", F(3, 32))):
        a = exact.Q(F(1, 2), F(-1, 2), 1-4*product)
        b = exact.Q(F(1, 2), F(1, 2), 1-4*product)
        cell("irrational_"+name, "irrational fold", FOLD, (1, product), [(a, b), (b, a)])
    cell("negative_discriminant", "absence fold", FOLD, (1, F(1, 4)+F(1, 2**54)))
    cell("bbox_false_positive", "absence", [(0, 0), (1, 0), (0, 1), (F(1, 5), F(1, 5))], (F(9, 10), F(9, 10)))
    cell("out_of_domain", "absence clipped_domain", IDENTITY, (F(3, 2), F(1, 2)))
    cell("point_domain", "clipped_domain", IDENTITY, (1, 1), [(1, 1)], domain=(1, 1, 1, 1))
    cell("line_domain", "clipped_domain rank_one", [(0, 0), (1, 0), (0, 0), (1, 0)],
         (1, 0), continua=[rectangle((1, 1, 0, 1))], domain=(1, 1, 0, 1))
    cell("line_absent", "clipped_domain absence", IDENTITY, (1, F(3, 2)), domain=(1, 1, 0, 1))
    cell("horizontal_domain", "clipped_domain", IDENTITY, (F(1, 2), 1), [(F(1, 2), 1)], domain=(0, 1, 1, 1))
    cell("empty_domain", "clipped_domain absence", IDENTITY, (0, 0), domain=(1, 0, 0, 1))
    cell("constant", "constant", [(2, 3)]*4, (2, 3), continua=[rectangle(UNIT)])
    cell("constant_absent", "constant absence", [(2, 3)]*4, (2, 4))
    diagonal = [(0, 0), (1, 0), (1, 0), (2, 0)]
    cell("diagonal", "rank_one", diagonal, (1, 0), continua=[curve((1, -1, -1, 0))])
    cell("rank_one_absent", "rank_one absence", diagonal, (3, 0))
    cell("isolated_corner", "rank_one", diagonal, (0, 0), [(0, 0)])
    cell("two_corners", "rank_one", [(0, 0), (1, 0), (1, 0), (0, 0)], (0, 0), [(0, 0), (1, 1)])
    cell("product_axes", "rank_one", [(0, 0), (0, 0), (0, 0), (1, 0)], (0, 0), continua=[curve((0, 0, 0, 1))])
    cell("isolated_and_curve", "rank_one", [(0, 0), (1, 0), (1, 0), (-1, 0)],
         (0, 0), [(0, 0)], [curve((0, 1, 1, -3), excluded_points=[(0, 0)])])
    cell("hyperbola", "rank_one", [(0, 0), (0, 0), (0, 0), (1, 0)],
         (F(1, 4), 0), continua=[curve((1, 0, 0, -4))])
    cell("zero_recovery", "rank_one", [(0, 0), (1, 0), (0, 0), (1, 1)],
         (0, 0), continua=[rectangle((0, 0, 0, 1))])
    cell("extraneous_resultant", "absence", [(0, 0), (1, 0), (0, 0), (1, 1)], (0, 1))
    for name, xa, ya, target, domain in (
        ("flat_x", [5, 5], [0, 1], (5, F(1, 2)), (0, 1, F(1, 2), F(1, 2))),
        ("flat_y", [0, 1], [5, 5], (F(1, 2), 5), (F(1, 2), F(1, 2), 0, 1)),
        ("plateau", [0, 1, 1, 2], [0, 1], (1, F(1, 2)), (1, 2, F(1, 2), F(1, 2))),
        ("both_flat", [5, 5], [7, 7], (5, 7), (0, 1, 0, 1)),
        ("flat_at_node", [5, 5], [0, 1, 2], (5, 1), (0, 1, 1, 1)),
        ("flat_at_x_node", [0, 1, 2], [5, 5], (1, 5), (1, 1, 0, 1)),
    ):
        grid(name, "flat_axis", xa, ya, target, continua=[rectangle(domain)])
    grid("flat_absent", "flat_axis absence", [5, 5], [0, 1], (6, F(1, 2)))
    grid("shared_edge", "shared_edge", [0, 1, 2], [0, 1, 2], (1, 1), [(1, 1)])
    grid("remote_overlap", "remote_overlap", [0, 1, 2, 3, 0, 1], [0, 1],
         (F(1, 2), F(1, 2)), [(F(1, 2), F(1, 2)), (F(23, 6), F(1, 2)), (F(9, 2), F(1, 2))])
    grid("hole", "hole absence", [0, 1, 2, 3], [0, 1, 2, 3], (F(3, 2), F(3, 2)), invalid=[(1, 1)])
    grid("hole_shared_edge", "hole shared_edge", [0, 1, 2], [0, 1], (1, F(1, 2)), [(1, F(1, 2))], invalid=[(0, 0)])
    for name, target, points, outside, options in (
        ("at_W", (3, F(1, 2)), [(3, F(1, 2))], [(3, F(1, 2))], {}),
        ("beyond_W", (3+F(1, 2**51), F(1, 2)), [], [], {}),
        ("center_lower", (F(-1, 2), F(1, 2)), [(0, 1)], [], {"center": True}),
        ("center_below", (F(-1, 2)-F(1, 2**53), F(1, 2)), [], [], {"center": True}),
        ("incomplete_edge", (F(5, 2), F(1, 2)), [], [], {"invalid": [(2, 0)]}),
        ("corner", (F(11, 4), F(11, 4)), [(F(11, 4), F(11, 4))], [], {}),
        ("at_WH", (3, 3), [(3, 3)], [(3, 3)], {}),
    ):
        grid(name, "outer_band", [0, 1, 2], [0, 1, 2], target, points, outside=outside,
             shape=(3, 3), band=True, **options)
    for name, target, points, options in (
        ("one_corner", (2, 2), [(2, 2)], {}),
        ("one_center_lower", (F(-1, 2), F(-1, 2)), [(0, 0)], {"center": True}),
        ("one_center_upper", (F(3, 2), F(3, 2)), [(2, 2)], {"center": True}),
        ("one_center_beyond", (F(3, 2)+F(1, 2**52), 0), [], {"center": True}),
        ("signed_edge", (2, F(1, 2)), [(0, F(1, 2))], {"step": (-1, 1), "offset": (2, 0)}),
    ):
        outside = [p for p in points if p[0] == 2 or p[1] == 2]
        grid(name, "outer_band clipped_domain", [0, 1], [0, 1], target, points,
             outside=outside, shape=(2, 2), band=True, **options)
    for center in (False, True):
        registration = "center" if center else "corner"
        for axis, axis_name in enumerate(("x", "y")):
            for side, limit, direction in (("lower", F(-1, 2) if center else F(0), -math.inf),
                                           ("upper", F(3, 2) if center else F(2), math.inf)):
                for location, value in (("edge", limit), ("beyond", F(math.nextafter(float(limit), direction)))):
                    target = [F(1, 2), F(1, 2)]
                    target[axis] = value
                    source = tuple(offset + (F(1, 2) if center else 0) + q
                                   for offset, q in zip((2, 3), target))
                    grid(f"band_{registration}_{side}_{axis_name}_{location}",
                         f"outer_band clipped_domain band_limits {registration}_{side}_band",
                         [0, 1], [0, 1], target,
                         [source] if location == "edge" else [], offset=(2, 3),
                         center=center, shape=(8, 8), band=True)
    for axis, axis_name in enumerate(("x", "y")):
        axes = [[0, 1], [0, 1]]
        axes[axis] = [0, 1, 3, 6]
        for side, center, q, root in (("upper", False, F(4), F(7, 3)),
                                      ("lower", True, F(1, 2), F(1))):
            target = [F(1, 2), F(1, 2)]
            target[axis] = q
            point = [F(1) if center else F(1, 2)]*2
            point[axis] = root
            shape = [2, 2] if center else [1, 1]
            shape[axis] = 4 if center else 3
            grid(f"band_interior_{side}_{axis_name}", f"outer_band clipped_domain band_limits interior_{side}_band",
                 *axes, target, [tuple(point)], center=center, shape=shape, band=True)
    for name, step, offset, domain, coefficients in (
        ("dense_curve", (1, 1), (0, 0), UNIT, (1, 0, 0, -4)),
        ("signed_curve", (-1, 1), (2, 0), (1, 2, 0, 1), (1, 0, -8, 4)),
    ):
        add(name, "dense_curve", {"x": [[0, 0], [0, 1]], "y": [[0, 0], [0, 0]],
            "target": (F(1, 4), 0), "options": {"shape": (2, 1), "band": False,
            "step": step, "offset": offset}}, continua=[curve(coefficients, domain)])
    # At cell (1,1), u=s-5/2 and v=t-7/2 expand the independent scalar equations.
    for name, nodes, target, coefficients, points in (
        ("source_hyperbola", [[9, 9, 9], [9, 0, 0], [9, 0, 1]], (F(1, 4), 0),
         (-34, 14, 10, -4), []),
        ("source_isolated_curve", [[9, 9, 9], [9, 0, 1], [9, 1, -1]], (0, 0),
         (F(-129, 4), F(23, 2), F(17, 2), -3), [(F(5, 2), F(7, 2))]),
    ):
        add(name, "dense_curve", {"x": nodes, "y": [[0]*3 for _ in range(3)],
            "target": target, "options": {"shape": (5, 6), "band": False,
                "center": True, "offset": (1, 2), "invalid": [(0, 0), (0, 1), (1, 0)]}},
            points, [curve(coefficients, (F(5, 2), F(7, 2), F(7, 2), F(9, 2)), points)])
    grid("signed_center_step", "outer_band clipped_domain", [0, 1], [0, 1],
         (F(1, 4), F(3, 4)), [(F(3, 2), F(5, 8))], step=(-2, F(1, 2)),
         offset=(3, 0), center=True, shape=(4, 2), band=True)
    grid("physical_clip", "outer_band clipped_domain absence", [0, 1], [0, 1],
         (F(7, 4), F(1, 2)), step=(2, 1), shape=(3, 2), band=True)
    grid("gdal_corner", "affine", list(range(4)), list(range(4)), (F(3, 2), F(5, 2)),
         [(F(3, 2), F(5, 2))], shape=(4, 4), band=True, gdal=True)
    grid("gdal_center", "affine", list(range(4)), list(range(4)), (F(1, 4), F(5, 4)),
         [(F(3, 4), F(7, 4))], shape=(4, 4), band=True, center=True, gdal=True)
    for u, v in ((F(7, 2), F(5, 2)), (F(15, 4), F(15, 4))):
        add(f"gdal_outer_{u}", "outer_band", {"x": [[i*(1+F(j, 8)) for i in range(4)] for j in range(4)],
            "y": [[j]*4 for j in range(4)], "target": (u*(1+v/8), v),
            "options": {"shape": (4, 4), "band": True}}, [(u, v)], gdal=True)
    return records


def discover(inp):
    if "nodes" in inp:
        return exact.solve_cell(inp["nodes"], inp["target"], inp["domain"])
    if "xaxis" in inp:
        x = [inp["xaxis"] for _ in inp["yaxis"]]
        y = [[v]*len(inp["xaxis"]) for v in inp["yaxis"]]
    else:
        x, y = inp["x"], inp["y"]
    return exact.solve_grid(x, y, inp["target"], **inp["options"])


def rectangle_union_equal(a, b):
    """Compare rational closed-box unions on every endpoint/midpoint stratum."""
    boxes = a+b
    if not boxes:
        return True
    require(all(not isinstance(v, exact.Q) or not v.b for c in boxes for v in c["domain"]),
            "irrational rectangle endpoint")
    def strata(k):
        ends = sorted({exact.rat(v.a if isinstance(v, exact.Q) else v)
                       for c in boxes for v in c["domain"][k:k+2]})
        return ends + [(x+y)/2 for x, y in zip(ends, ends[1:])]
    return all(any(exact.point_in((x, y), c["domain"]) for c in a) ==
               any(exact.point_in((x, y), c["domain"]) for c in b)
               for x in strata(0) for y in strata(2))


def compare(actual, expected, label):
    require(actual["kind"] == expected["kind"], label+": classification")
    require(exact.same_points(actual["points"], expected["points"]), label+": roots")
    a, b = list(actual["continua"]), list(expected["continua"])
    if all(c["type"] == "rectangle" for c in a+b):
        equal = rectangle_union_equal(a, b)
    else:
        def same(c, d):
            return (c["type"] == d["type"] and c["domain"] == d["domain"] and
                    c.get("coefficients") == d.get("coefficients") and
                    exact.same_points(c.get("excluded_points", []), d.get("excluded_points", [])))
        equal = len(a) == len(b) and all(any(same(c, d) for d in b) for c in a)
    require(equal, label+": continua")


def verify(records, pins=None):
    populations = Counter()
    classifications = Counter()
    outputs = {}
    for case in records:
        label, inp = case["id"], case["input"]
        require(label not in outputs, "duplicate case")
        sol = discover(inp)
        compare(sol, case["expected"], label)
        if "xaxis" in inp:
            axis = exact.separable(inp["xaxis"], inp["yaxis"], inp["target"], **inp["options"])
            compare(sol, axis, label+": independent axes")
        out = {k: sol[k] for k in ("kind", "points", "continua")}
        out["outside_points"] = []
        if "options" in inp:
            w, h = inp["options"]["shape"]
            out["outside_points"] = [p for p in sol["points"] if not (0 <= p[0] < w and 0 <= p[1] < h)]
        require(exact.same_points(out["outside_points"], case["expected"]["outside_points"]), label+": half-open coverage")
        if pins is not None:
            compare(out, pins[label], label+": pin")
            require(exact.same_points(out["outside_points"], pins[label]["outside_points"]), label+": coverage pin")
        outputs[label] = out
        populations.update(case["populations"])
        classifications[sol["kind"]] += 1
    for kind in ("finite", "absent", "continuum"):
        require(classifications[kind] > 0, "empty classification: "+kind)
    for pop in POPULATIONS:
        require(populations[pop] > 0, "empty population: "+pop)
    require(set(populations) == set(POPULATIONS), "unknown population")
    if pins is not None:
        require(set(pins) == set(outputs), "pin membership")
    return outputs, {"populations": dict(populations), "classifications": dict(classifications),
                     "cases": len(outputs), "isolated_points": sum(len(v["points"]) for v in outputs.values())}


def dump(value):
    return json.dumps(exact.encode(value), indent=2, sort_keys=True, allow_nan=False)+"\n"


def decode(value):
    if isinstance(value, list):
        return tuple(decode(v) for v in value)
    if isinstance(value, dict):
        if set(value) == {"fraction"}:
            return F(value["fraction"])
        if set(value) == {"a", "b", "sqrt"}:
            return exact.Q(value["a"], value["b"], value["sqrt"])
        return {k: decode(v) for k, v in value.items()}
    return value


def load(path):
    def pairs(items):
        require(len(dict(items)) == len(items), "duplicate JSON key")
        return dict(items)
    return decode(json.loads(path.read_text(), object_pairs_hook=pairs))


def manifest(directory, records):
    def file(path):
        return {"path": os.path.relpath(path, directory),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    generator = ROOT / "scripts/generate_geolocation_oracle.py"
    oracle = ROOT / "scripts/geolocation_exact.py"
    return {"$schema": "https://curaster.local/schemas/fixture-oracle-manifest-v1.json",
        "manifest_type": "curaster-fixture-oracle-manifest", "schema_version": 1,
        "fixtures": [{"id": "geolocation-exact-root-sets", "artifact": file(directory/"inputs.json"),
            "source": {"id": "synthetic-bilinear-equations", "file": file(generator),
                "provenance": {"kind": "first-party", "origin": "scripts/generate_geolocation_oracle.py",
                    "revision": file(generator)["sha256"], "retrieved_on": "repository generation",
                    "description": "Exact analytical synthetic metadata; no external source code adopted."},
                "license": {"name": "Apache License 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0",
                    "record": file(ROOT/"LICENSE"), "redistribution": "allowed", "required_notice": None}},
            "recipe": {"kind": "generation", "id": "geolocation-exact-root-sets", "version": "1",
                "seed": 0, "tool": {"name": "Python stdlib Fraction/quadratic fields", "version": "1"},
                "command": ["python", "-m", "scripts.generate_geolocation_oracle"],
                "options": {"domain": "closed complete cells and clipped outer band"},
                "inputs": [file(generator), file(oracle), file(ROOT/"scripts/geolocation_gdal.py")]},
            "structure": {"format_family": "geometry-test-metadata", "container": "JSON",
                "width": len(records), "height": 1, "components": 2, "dtype": "exact rational/quadratic",
                "sample_bits": 8, "byte_order": "UTF-8", "interleave": "JSON records",
                "organization": "case array", "block": None, "compression": "none", "predictor": "none",
                "levels": 1, "source_window": None, "metadata": {"sample_bits_meaning": "UTF-8 code unit"}},
            "oracle": {"producer": {"name": "independent exact bilinear elimination", "version": "1"},
                "driver": {"required": "stdlib-exact", "observed": "stdlib-exact"},
                "options": {"root_order": "unordered", "comparison": "exact",
                    "gdal_comparator": file(directory/"gdal.json")},
                "pixels": file(directory/"roots.json"), "status": None, "expected_error": None},
            "expectation": {"support_classification": "required", "outcome": "success",
                "failure_phase": None, "destination_mutation": "expected-output"}}]}


def run(directory=DEFAULT, check=False, gdal=False):
    records = cases()
    roots, report = verify(records)
    if not check:
        directory.mkdir(parents=True, exist_ok=True)
    if not check or gdal:
        from scripts.geolocation_gdal import observe
        observed = dump(observe(records))
        if check:
            require((directory/"gdal.json").read_text() == observed, "GDAL observations differ")
        else:
            (directory/"gdal.json").write_text(observed)
    if not check:
        (directory/"inputs.json").write_text(dump(records))
        (directory/"roots.json").write_text(dump(roots))
        (directory/"SOURCE_MANIFEST.json").write_text(dump(manifest(directory, records)))
    else:
        stored = load(directory/"inputs.json")
        _, report = verify(stored, load(directory/"roots.json"))
        require((directory/"inputs.json").read_text() == dump(records), "input regeneration differs")
        require((directory/"roots.json").read_text() == dump(roots), "root regeneration differs")
        require((directory/"SOURCE_MANIFEST.json").read_text() == dump(manifest(directory, records)), "manifest regeneration differs")
    verify_manifest(directory/"SOURCE_MANIFEST.json", repository_root=ROOT.parent)
    if not check or gdal:
        report["gdal"] = json.loads(observed)["populations"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--gdal", action="store_true",
                        help="with --check, rerun GDAL 3.8.4 comparisons; regeneration always runs GDAL")
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.check, args.gdal), sort_keys=True))
