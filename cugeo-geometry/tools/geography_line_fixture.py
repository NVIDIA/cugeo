#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline renderer/freezer/checker of SDK Point/LineString geography Distance.

Owns backends/cuda/tests/geometry/fixtures/geography-lines/{inputs.json,
capture.sql,rows.jsonl,sdk.tsv,manifest.json}. generate consumes external native
JSONL and a native identity. No command invokes a reference client.
"""

import argparse
import json
import math
from pathlib import Path
from random import Random
import struct

import geography_arc_fixture as arcs
import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "backends/cuda/tests/geometry/fixtures/geography-lines"
DIRECTORY = ROOT / FIXTURE


def wkt(points):
    if points is None:
        return None
    return ("POINT" if len(points) == 1 else "LINESTRING") + "(" + ",".join(
        f"{x!r} {y!r}" for x, y in points) + ")"


def cases():
    out = []
    for case in arcs.cases():
        expectation = case["expectation"]
        if expectation == "model-topology":
            if case.get("allow_unresolved") or arcs.topology.topology(case) != "intersects":
                continue
            expectation = "model-zero"
        witness = None
        if expectation == "analytic-latitude-gap":
            x, h = case["right"][0]
            witness = [wkt([[x, 0]]), wkt([[x, h]])]
        if expectation == "model-plane-distance":
            witness = [wkt(case["left"]), "POINT(-26.923179689470196 -33.37492883060612)"]
        if expectation == "model-endpoint-distance":
            witness = [wkt(case["left"]), wkt(case["right"][:1])]
        if expectation == "model-identity-distance" and case.get("allow_unresolved"):
            expectation = "unresolved"
        if expectation == "model-meridian-member":
            arcs.model_angle(case)
            expectation = "model-zero"
        out.append({"id": case["id"], "left": wkt(case["left"]), "right": wkt(case["right"]),
                    "expectation": expectation, "witness": witness})
    rng = Random(3210)
    for i in range(500):
        lon, lat = rng.uniform(-150, 150), rng.uniform(-60, 60)
        if i < 100:
            offset, delta = rng.uniform(.05, .4), rng.uniform(-.002, .002)
            north, east = (lon, lat + offset + delta), (lon + offset, lat)
            outer = lon + 3*offset, lat + 3*offset
            track = [north, (lon-offset, north[1]), (lon-offset, outer[1]), outer,
                     (outer[0], lat-offset), (east[0], lat-offset), east]
        else:
            track = [(lon+rng.uniform(-10, 10), lat+rng.uniform(-10, 10)) for _ in range(7)]
        out.append({"id": f"varying-point-line-{i:03}", "left": wkt([(lon, lat)]),
                    "right": wkt(track), "expectation": "native", "witness": None})
    for i in range(48):
        point = lambda: (rng.uniform(-180, 180), rng.uniform(-85, 85))
        out.append({"id": f"varying-lines-{i:02}", "left": wkt([point() for _ in range(5)]),
                    "right": wkt([point() for _ in range(4)]), "expectation": "native", "witness": None})
    for name, left, right in [
        ("long-line-last-minimum", [[0, 0]], [[1, 20-i*.2] for i in range(101)]),
        ("long-line-last-crossing", [[-2, 0], [2, 0]], [[0, 20-i*.2] for i in range(102)]),
    ]:
        out.append({"id": name, "left": wkt(left), "right": wkt(right),
                    "expectation": "native", "witness": None})
    for name, left, right in [
        ("line-empty", "LINESTRING EMPTY", "POINT(0 0)"),
        ("point-empty", "POINT EMPTY", "LINESTRING(0 0,1 1)"),
        ("line-null", None, "LINESTRING(0 0,1 1)"),
        ("empty-null", "LINESTRING EMPTY", None),
        ("varying-repeats", "LINESTRING(0 0,0 0,0 1,0 1,0 2)", "POINT(1 1)"),
        ("overlap-parts", "LINESTRING(13 -30,13 -10,13 10,13 20)", "LINESTRING(13 -20,13 0,13 40)"),
        ("same-witness", "POINT(0 1)", "LINESTRING(0 0,-10 0,0 0,10 0)"),
        ("ignore-zm", "POINT ZM(1 0 100 -500)", "LINESTRING ZM(0 0 -200 123,0 1 999 0)"),
        ("tie-forward", "POINT(0 37)", "LINESTRING(0 36,0 29,-40 29,-40 45,0 45,0 38)"),
        ("tie-reversed", "POINT(0 37)", "LINESTRING(0 38,0 45,-40 45,-40 29,0 29,0 36)"),
        ("near-tie-south", "POINT(0 37)", "LINESTRING(0 36.00000000000001,0 29,-40 29,-40 45,0 45,0 38)"),
        ("near-tie-north", "POINT(0 37)", "LINESTRING(0 36,0 29,-40 29,-40 45,0 45,0 37.99999999999999)"),
        ("flat-witnesses", "POINT(90 0)", "LINESTRING(0 -20,0 20)"),
    ]:
        out.append({"id": name, "left": left, "right": right, "witness": None,
                    "expectation": "native"})
    return out


def manifest_sets():
    return {DIRECTORY: {"cases": [c["id"] for c in cases()]}}


def geography(value):
    return "NULL::geography" if value is None else f"'SRID=4326;{value}'::geography"


def sql():
    values = []
    for c in cases():
        witness = c["witness"] or [None, None]
        values.append("(" + ",".join(["'"+c["id"]+"'", *map(geography,
            [c["left"], c["right"], *witness])]) + ")")
    return ("-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "-- SPDX-License-Identifier: Apache-2.0\n"
            "WITH authored(id,a,b,u,v) AS (VALUES\n" + ",\n".join(values) + ")\n"
            "SELECT json_build_object('id',id,'sphere',ST_Distance(a,b,false),"
            "'spheroid',ST_Distance(a,b,true),'reverse_sphere',ST_Distance(b,a,false),"
            "'reverse_spheroid',ST_Distance(b,a,true),'witness_sphere',ST_Distance(u,v,false),"
            "'witness_spheroid',ST_Distance(u,v,true),'left_ewkb',encode(a::bytea,'hex'),"
            "'right_ewkb',encode(b::bytea,'hex')) FROM authored ORDER BY id;\n")


def rows(text):
    records = [json.loads(line) for line in text.splitlines()]
    if [r["id"] for r in records] != sorted(c["id"] for c in cases()):
        raise ValueError("captured line rows differ from authored cases")
    authored = {c["id"]: c for c in cases()}
    for r in records:
        for k in ("sphere", "spheroid", "reverse_sphere", "reverse_spheroid", "witness_sphere", "witness_spheroid"):
            if r[k] is not None and (not math.isfinite(r[k]) or r[k] < 0):
                raise ValueError("invalid captured distance")
        for side in ("left", "right"):
            value = authored[r["id"]][side]
            expected = None
            if value is not None:
                point = value.startswith("POINT")
                head = value.split("(")[0].replace("EMPTY", "")
                z, m = "Z" in head, "M" in head
                dimension = 2+z+m
                coordinates = [] if "EMPTY" in value else [tuple(map(float, p.split()))
                    for p in value[value.index("(")+1:-1].split(",")]
                expected = struct.pack("<BII", 1, (1 if point else 2) | 0x20000000 |
                                       (0x80000000 if z else 0) | (0x40000000 if m else 0), 4326)
                if point:
                    expected += struct.pack("<"+"d"*dimension, *(coordinates[0] if coordinates else [math.nan]*dimension))
                else:
                    expected += struct.pack("<I", len(coordinates))
                    expected += b"".join(struct.pack("<"+"d"*dimension, *p) for p in coordinates)
                expected = expected.hex()
            if r[side+"_ewkb"] != expected:
                raise ValueError("native EWKB differs from authored typed binary64 input")
    return {r["id"]: r for r in records}


def rendered(records):
    import mpmath as mp
    from point_threshold_model import ellipsoid

    with mp.workdps(110):
        meridian_low, meridian_high = ellipsoid((0., 10.), (0., 0.))
        point_equator_meters = float((meridian_low + meridian_high) / 2)
        opposite_low, opposite_high = ellipsoid((180., 0.), (0., 0.))
        opposite_meters = float((opposite_low + opposite_high) / 2)
    authored = {case["id"]: case for case in arcs.cases()}
    tsv = ["# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
           "# SPDX-License-Identifier: Apache-2.0"]
    for c in cases():
        r = records[c["id"]]
        for reverse in (False, True):
            left, right = (c["right"], c["left"]) if reverse else (c["left"], c["right"])
            for mode in ("sphere", "spheroid"):
                expected = r[("reverse_" if reverse else "")+mode]
                if mode == "sphere" and c["expectation"] in (
                        "model-identity-distance", "model-meridian-distance", "model-axis-limit-distance"):
                    expected = arcs.model_angle(authored[c["id"]])*6378137*(1-1/(3*298.257223563))
                if c["witness"]:
                    expected = r["witness_"+mode]
                if c["expectation"] == "model-zero":
                    expected = 0.0
                model_disjoint = c["expectation"] in ("model-identity-distance", "model-meridian-distance",
                    "model-plane-distance", "model-endpoint-distance", "model-axis-limit-distance", "analytic-latitude-gap")
                if c["expectation"] == "antipodal":
                    outcome = "UNSUPPORTED"
                elif mode == "spheroid" and c["id"] == "symmetric-midpoint-ulp":
                    # The WGS84 metric coefficients enclose every unit-sphere length
                    # between 6,335,000 and 6,400,000 times its angle.
                    angle = arcs.model_angle(authored[c["id"]])
                    outcome = repr(angle * (6335000 + 6400000) / 2)
                elif c["expectation"] == "model-opposite-short-distance":
                    angle = arcs.model_angle(authored[c["id"]])
                    outcome = repr(angle * 6378137 * (1 - 1 / (3 * 298.257223563))
                                   if mode == "sphere" else opposite_meters)
                elif c["expectation"] == "unresolved":
                    outcome = "EVALUATION_FAILED"
                elif mode == "spheroid" and c["id"] == "point-interior":
                    outcome = repr(point_equator_meters)
                elif mode == "spheroid" and expected is not None and (expected != 0 or model_disjoint):
                    continue
                else:
                    outcome = "NULL" if expected is None else repr(expected)
                tsv.append("\t".join([c["id"]+("/rl" if reverse else "/lr"), mode,
                    left or "NULL", right or "NULL", outcome,
                    r[("right" if reverse else "left")+"_ewkb"] or "NULL",
                    r[("left" if reverse else "right")+"_ewkb"] or "NULL"]))
    return {"inputs.json": ("[\n" + ",\n".join(json.dumps(c, sort_keys=True) for c in cases()) + "\n]\n").encode(),
            "capture.sql": sql().encode(), "sdk.tsv": ("\n".join(tsv)+"\n").encode()}


def fields():
    return {"generator": "tools/geography_line_fixture.py", "authorship": "cuGeo-authored",
            "cases": [c["id"] for c in cases()], "comparison": {"sphere_absolute_m": 1e-6,
            "spheroid": "exact topology zero, independent meridian and near-zero controls; other positive minima are covered by the independent whole-family fixture",
            "null_empty": "exact", "unresolved": "typed numerical evaluation failure"},
            "reference_defects": "Retained spherical arc witnesses use native Point distance at independently "
            "derived closest locations; the oblique near-antipodal witness comes from a 100-digit vector-plane model. "
            "The raw native spheroid values remain part of the reference capture."}


def check(directory=DIRECTORY):
    manifest = json.loads((directory/"manifest.json").read_text())
    records = rows((directory/"rows.jsonl").read_text())
    problems = manifest_cases.problems(manifest, manifest_sets()[DIRECTORY])
    if problems:
        raise ValueError(problems)
    oracle_manifest.check(directory, manifest, rendered=rendered(records), fields=fields(), capture=sql())
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "generate", "check"))
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    if args.command == "render":
        print(sql(), end="")
        return
    if args.command == "generate":
        if not args.capture or not args.identity:
            parser.error("generate requires externally captured --capture and --identity")
        identity = json.loads(args.identity.read_text())
        oracle_manifest.check_identity(identity["reference"])
        raw = args.capture.read_bytes()
        records = rows(raw.decode())
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        for name, data in {**rendered(records), "rows.jsonl": raw}.items():
            (DIRECTORY/name).write_bytes(data)
        (DIRECTORY/"manifest.json").write_bytes(oracle_manifest.seal(
            DIRECTORY, {**fields(), "reference": identity["reference"]}, capture=sql()))
    print(f"line geography fixture: {check()} sealed cases checked")


if __name__ == "__main__":
    main()
