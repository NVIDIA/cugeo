#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline renderer/checker and freezer of cuGeo-authored spherical arc inputs.

Owns backends/cuda/tests/geometry/fixtures/geography-arcs/
{inputs.json,capture.sql,rows.jsonl,cases.hpp,axis_limit.hpp,manifest.json}.
render emits capture SQL; generate consumes externally captured
JSONL and a native identity manifest. No command invokes a reference.
check verifies seals, input completeness and rendered files without services.
"""

import argparse
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
from random import Random
import struct

import manifest_cases
import oracle_manifest
import spherical_topology_cases as topology

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "backends/cuda/tests/geometry/fixtures/geography-arcs"
DIRECTORY = ROOT / FIXTURE


def cases():
    rng = Random(3209)
    result = []

    def add(name, a, b, expectation="native"):
        result.append({"id": name, "left": a, "right": b, "expectation": expectation})

    def point():
        return [rng.uniform(-180, 180), rng.uniform(-90, 90)]

    for i in range(800):
        add(f"global-lines-{i:03}", [point(), point()], [point(), point()])
    for i in range(128):
        add(f"global-point-line-{i:03}", [point()], [point(), point()])
    authored = [
        ("point-interior", [[0, 10]], [[-20, 0], [20, 0]]),
        ("point-endpoint-min", [[30, 10]], [[-20, 0], [20, 0]]),
        ("point-on-equator", [[0, 0]], [[-20, 0], [20, 0]]),
        ("point-on-meridian", [[13, 5]], [[13, -20], [13, 20]]),
        ("shared-endpoint", [[1, 2], [3, 4]], [[3, 4], [5, 6]]),
        ("reversed-edge", [[1, 2], [3, 4]], [[3, 4], [1, 2]]),
        ("equator-overlap", [[-30, 0], [20, 0]], [[-10, 0], [40, 0]]),
        ("equator-disjoint", [[-30, 0], [-20, 0]], [[10, 0], [40, 0]]),
        ("equator-dateline-overlap", [[170, 0], [-170, 0]], [[175, 0], [-175, 0]]),
        ("equator-dateline-gap", [[170, 0], [-170, 0]], [[-20, 0], [20, 0]]),
        ("meridian-overlap", [[13, -30], [13, 20]], [[13, -10], [13, 40]]),
        ("meridian-disjoint", [[0, -30], [0, -20]], [[0, 10], [0, 40]]),
        ("general-meridian-disjoint", [[13, -30], [13, -20]], [[13, 10], [13, 40]]),
        ("polar-branch-member", [[10, 85]], [[10, 80], [10, 90]]),
        ("general-meridian-pole-member", [[0, 90]], [[13, 80], [-167, 80]]),
        ("polar-meridian-overlap", [[10, 80], [10, 90]], [[10, 85], [10, 89]]),
        ("symmetric-oblique-member", [[0, 0]], [[-20, -10], [20, 10]]),
        ("symmetric-dateline-member", [[180, 0]], [[160, -10], [-160, 10]]),
        ("equator-crossing", [[-20, 0], [20, 0]], [[0, -20], [0, 20]]),
        ("pole-crossing", [[0, 80], [180, 80]], [[90, 80], [-90, 80]]),
        ("pole-endpoint", [[40, 90]], [[-70, 90], [0, 80]]),
        ("dateline-crossing", [[170, 10], [-170, 10]], [[180, 0], [180, 20]]),
        ("dateline-endpoint", [[180, 10]], [[-180, 10], [-160, 20]]),
        ("degenerate-left", [[1, 2], [1, 2]], [[20, 10], [30, 20]]),
        ("degenerate-both", [[1, 2], [1, 2]], [[20, 10], [20, 10]]),
        ("degenerate-equal", [[-0.0, 0], [0, -0.0]], [[0, 0], [0, 0]]),
        ("degenerate-poles", [[20, 90], [-40, 90]], [[0, 80], [0, 90]]),
        ("projection-pole", [[0, 90]], [[-20, 0], [20, 0]]),
        ("oblique-disjoint", [[-73, 41], [-72, 42]], [[10, 50], [11, 51]]),
        ("near-antipodal-equator", [[0, 30]], [[0, 0], [179.999999, 0]]),
        ("near-antipodal-meridian", [[20, 0]], [[0, -89.999999], [0, 90]]),
        ("near-antipodal-oblique", [[90, 10]], [[21, 37], [-158.999999, -37.000001]]),
        ("short-oblique", [[21.1, 37.1]], [[21, 37], [21.0000000001, 37.0000000001]]),
    ]
    for name, a, b in authored:
        add(name, a, b)
    add("near-antipodal-interior", [[-32, -30]], [[21, 37], [-158.999999, -37.000001]], "model-plane-distance")
    for gap in (1e-5, 1e-8, 1e-11):
        add(f"parallel-gap-{gap}", [[-20, 0], [20, 0]], [[-10, gap], [10, gap]],
            "analytic-latitude-gap" if gap < 1e-5 else "native")
        add(f"endpoint-gap-{gap}", [[-20, 0], [0, 0]], [[gap, 0], [20, 0]])
    add("antipodal-equator", [[0, 30]], [[0, 0], [180, 0]], "antipodal")
    add("antipodal-oblique", [[0, 30]], [[21, 37], [-159, -37]], "antipodal")
    add("antipodal-poles", [[0, 30]], [[70, -90], [10, 90]], "antipodal")
    add("near-antipodal-ulp", [[90, 10]], [[21, 37], [-158.99999999999997, -37]], "model-endpoint-distance")
    add("subnormal-antipodal-meridian", [[90, 10]], [[13, 1e-320], [-167, 2e-320]], "model-meridian-distance")
    add("subnormal-antipodal-nonmeridian", [[90, 10]], [[1e-320, 37], [180, -37]], "model-axis-limit-distance")
    for name, p, a, b in [
        ("subnormal-meridian-member", [13, 0], [13, -5e-324], [13, 5e-324]),
        ("subnormal-north-member", [13, 45], [13, 1e-320], [-167, 2e-320]),
        ("subnormal-south-member", [13, -45], [13, -1e-320], [-167, -2e-320]),
    ]:
        add(name, [p], [a, b], "model-meridian-member")
    for name, p, a, b in [
        ("subnormal-meridian-gap", [13, 2e-320], [13, -1e-320], [13, 1e-320]),
        ("subnormal-angular-underflow", [0, 1e-323], [0, -5e-324], [0, 5e-324]),
    ]:
        add(name, [p], [a, b], "model-identity-distance")
        result[-1]["allow_unresolved"] = name == "subnormal-angular-underflow"
    for gap in (math.ulp(0.), 1e-320, 1e-310, 1e-160):
        add(f"opposite-short-{gap}", [[180, 0]], [[0, 0], [gap, gap]],
            "model-opposite-short-distance")
    return result + topology.identity_cases() + topology.cases()


def manifest_sets():
    return {DIRECTORY: {"cases": [c["id"] for c in cases()]}}


def shape(points):
    coordinates = ",".join(f"{x!r} {y!r}" for x, y in points)
    return f"'SRID=4326;{'POINT' if len(points) == 1 else 'LINESTRING'}({coordinates})'::geography"


def sql():
    values = ",\n".join(f"('{c['id']}',{shape(c['left'])},{shape(c['right'])})" for c in cases())
    return ("-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "-- SPDX-License-Identifier: Apache-2.0\n"
            "WITH authored(id,a,b) AS (VALUES\n" + values + ")\n"
            "SELECT json_build_object('id',id,'sphere_m',ST_Distance(a,b,false),"
            "'reverse_m',ST_Distance(b,a,false),'left_ewkb',encode(a::bytea,'hex'),"
            "'right_ewkb',encode(b::bytea,'hex')) FROM authored ORDER BY id;\n")


def load_rows(text):
    rows = [json.loads(line) for line in text.splitlines()]
    authored = {c["id"]: c for c in cases()}
    expected = sorted(authored)
    if [row["id"] for row in rows] != expected:
        raise ValueError("capture rows differ from authored cases")
    for row in rows:
        for field in ("sphere_m", "reverse_m"):
            if not isinstance(row[field], (int, float)) or not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"invalid distance: {row['id']}/{field}")
        for side in ("left", "right"):
            points = authored[row["id"]][side]
            family = 1 if len(points) == 1 else 2
            ewkb = struct.pack("<BII", 1, 0x20000000 | family, 4326)
            if family == 2:
                ewkb += struct.pack("<I", len(points))
            ewkb += b"".join(struct.pack("<dd", *p) for p in points)
            if bytes.fromhex(row[side+"_ewkb"]) != ewkb:
                raise ValueError(f"captured geometry differs from authored input: {row['id']}/{side}")
    return {row["id"]: row for row in rows}


PI = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679821480865132823066470938446")


def model_angle(case):
    """Independent Decimal models on exact binary64 angles; verify the minimizing branch."""
    if case["expectation"] == "model-identity-distance":
        return topology.identity_angle(case)
    if case["expectation"] == "model-opposite-short-distance":
        p, a, b = case["left"][0], *case["right"]
        if not (p == [180, 0] and a == [0, 0] and 0 < b[0] == b[1] <= 1e-160):
            raise ValueError("opposite short arc proof domain differs")
        # Triangle inequality bounds the change from pi by 2*gap*pi/180,
        # below 4e-162 radians throughout this exact-input family.
        return float(PI)
    with localcontext() as ctx:
        ctx.prec = 120

        def dot(a, b):
            return sum(x*y for x, y in zip(a, b))

        def cross(a, b):
            return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

        def trig(x):
            s, c, ts, tc = x, Decimal(1), x, Decimal(1)
            for k in range(1, 128):
                ts *= -x*x/((2*k)*(2*k+1))
                tc *= -x*x/((2*k-1)*(2*k))
                s += ts
                c += tc
            return s, c

        def vector(p):
            lon, lat = (Decimal(float(v))*PI/180 for v in p)
            sl, cl = trig(lon)
            sp, cp = trig(lat)
            return [cp*cl, cp*sl, sp]

        if case["expectation"] == "analytic-latitude-gap":
            return float(Decimal(float(case["right"][0][1]))*PI/180)
        if case["expectation"] == "model-meridian-member":
            p, a, b = case["left"][0], *case["right"]
            same_branch = a[0] == b[0] == p[0] and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
            total = Decimal(a[1])+Decimal(b[1])
            polar_branch = abs(Decimal(a[0])-Decimal(b[0])) == 180 and total != 0 and (
                (p[0] == a[0] and (Decimal(p[1])-Decimal(a[1]))*total >= 0) or
                (p[0] == b[0] and (Decimal(p[1])-Decimal(b[1]))*total >= 0))
            if not (same_branch or polar_branch):
                raise ValueError("independent exact meridian membership proof fails")
            return 0.0
        if case["expectation"] not in ("model-plane-distance", "model-endpoint-distance", "model-meridian-distance", "model-axis-limit-distance"):
            return 0.0
        if case["expectation"] == "model-axis-limit-distance":
            q, a, b = case["left"][0], *case["right"]
            if not (q == [90, 10] and 0 < a[0] < 1e-300 and b[0] == 180 and a[1] == -b[1] == 37):
                raise ValueError("independent limiting-plane proof domain fails")
            _, ca = trig(Decimal(a[1])*PI/180)
            sq, _ = trig(Decimal(q[1])*PI/180)
            numerator = ca*sq
            denominator = (1-numerator*numerator).sqrt()
        elif case["expectation"] == "model-meridian-distance":
            q, a, b = case["left"][0], *case["right"]
            if not (Decimal(a[0])-Decimal(b[0])==180 and 0<a[1]<b[1]<1e-300):
                raise ValueError("model minor northern meridian proof fails")
            sp, cp = trig(Decimal(q[1])*PI/180)
            sd, cd = trig((Decimal(q[0])-Decimal(a[0]))*PI/180)
            if not (sp>Decimal("0.1") and cp>0 and cd>0):
                raise ValueError("model meridian projection is not interior")
            numerator = abs(cp*sd)
            denominator = (1-numerator*numerator).sqrt()
        else:
            p, a, b = map(vector, [case["left"][0], *case["right"]])
            n = cross(a, b)
            foot = [x-dot(p, n)*y/dot(n, n) for x, y in zip(p, n)]
            if case["expectation"] == "model-endpoint-distance":
                if not (dot(cross(a, foot), n) < 0 and dot(cross(foot, b), n) < 0 and dot(p, a)>dot(p, b)>-1):
                    raise ValueError("model nearest endpoint proof fails")
                numerator, denominator = dot(cross(p, a), cross(p, a)).sqrt(), dot(p, a)
            else:
                if not (dot(cross(a, foot), n) > 0 and dot(cross(foot, b), n) > 0):
                    raise ValueError("model projection is not interior")
                numerator, denominator = abs(dot(p, n)), dot(cross(p, n), cross(p, n)).sqrt()
        if denominator<=0:
            raise ValueError("model angle lies outside the admitted positive-dot quadrant")
        ratio = numerator/denominator
        scale = 1
        while ratio >= Decimal("0.1"):
            ratio /= 1+(1+ratio*ratio).sqrt()
            scale *= 2
        term, angle = ratio, ratio
        for k in range(1, 128):
            term *= -ratio*ratio
            angle += term/(2*k+1)
        return float(angle*scale)


def header(rows):
    lines = ["// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
             "// SPDX-License-Identifier: Apache-2.0", "", "#pragma once", "",
             "// Generated by tools/geography_arc_fixture.py from sealed native rows.",
             "static const FrozenCase frozen_cases[] = {"]
    for c in cases():
        row = rows[c["id"]]
        a, b = c["left"], c["right"]
        coords = (a + a if len(a) == 1 else list(a)) + b
        positions = ",".join("{" + f"{float(x).hex()},{float(y).hex()}" + "}" for x, y in coords)
        expectation = c["expectation"]
        analytic = expectation in ("analytic-latitude-gap", "model-plane-distance", "model-endpoint-distance", "model-meridian-distance", "model-identity-distance", "model-axis-limit-distance", "model-opposite-short-distance")
        state = "disjoint" if analytic else (
            ("intersects" if row["sphere_m"] == 0 else "disjoint") if expectation == "native" else expectation)
        if expectation == "model-meridian-member":
            model_angle(c)
            state = "intersects"
        topology_only = expectation == "model-topology"
        if topology_only:
            state = topology.topology(c)
        lines.append("    {" + f'"{c["id"]}",{str(len(a)==1).lower()},{{{positions}}},'
                     f'{float(row["sphere_m"]).hex()},{float(row["reverse_m"]).hex()},State::{state},'
                     f'{model_angle(c).hex()},{str(topology_only).lower()},'
                     f'{str(c.get("allow_unresolved", False)).lower()}' + "},")
    return ("\n".join(lines + ["};", ""])).encode()


def axis_limit_header():
    case, = [c for c in cases() if c["expectation"] == "model-axis-limit-distance"]
    angle = model_angle(case)
    radii = (800000., 950000.)
    # The metric of the ellipsoid in geodetic angles stretches every spherical path
    # by between 6335000 and 6400000 meters per radian. The min preserves both bounds.
    lower = 6335000 * math.nextafter(angle, 0)
    upper = 6400000 * math.nextafter(angle, math.inf)
    if not radii[0] < lower < upper < radii[1]:
        raise ValueError("axis-limit radii must strictly bracket the WGS84 minimum")
    points = ",".join("{" + f"{float(x).hex()},{float(y).hex()}" + "}"
                      for x, y in case["left"] + case["right"])
    return ("// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "// SPDX-License-Identifier: Apache-2.0\n\n#pragma once\n\n"
            f"constexpr double axis_limit_points[][2] = {{{points}}};\n"
            f"constexpr double axis_limit_radii[] = {{{radii[0].hex()},{radii[1].hex()}}};\n").encode()


def rendered(rows):
    inputs = "[\n" + ",\n".join(json.dumps(c, sort_keys=True) for c in cases()) + "\n]\n"
    return {"inputs.json": inputs.encode(),
            "capture.sql": sql().encode(), "cases.hpp": header(rows), "axis_limit.hpp": axis_limit_header()}


def fields():
    return {"generator": "tools/geography_arc_fixture.py",
            "authorship": "cuGeo-authored", "cases": [c["id"] for c in cases()],
            "comparison": {"sphere_absolute_m": 1e-6, "topology": "exact or explicitly unresolved",
                           "scope": "Point/minor-arc and minor-arc pairs, with axis-limit WGS84 radius brackets"},
            "topology_model": "tools/spherical_topology_cases.py evaluates exact binary64 angles "
            "with 120-digit Decimal arithmetic, 200 Taylor terms, and a 1e-95 sign floor. "
            "The 1e-300 equatorial gap uses exact ordered longitude intervals. "
            "Short crossings require the model state; near-incidence guards permit unresolved. "
            "Raw native distances are retained but do not grade these topology-only cases.",
            "identity_model": "120-digit Cartesian projection and endpoint minima grade exact-identity "
            "negative controls; disjoint meridian intervals use exact latitude gaps. Obtuse angles "
            "use pi minus an independently evaluated atan. The ULP midpoint control may remain "
            "unresolved but may not become an intersection or publish zero as a disjoint distance.",
            "opposite_short_model": "The Point is antipodal to the first endpoint. "
            "The whole minor arc lies in its opposite open hemisphere; its spherical minimum "
            "is an endpoint. Triangle inequality bounds its distance from pi by "
            "2*gap*pi/180 < 4e-162 radians, below the metric comparison limit.",
            "reference_defects": {
                "analytic-latitude-gap": "The native metric returns zero for disjoint arcs. "
                "The equatorial arc contains the endpoint longitudes of the positive-latitude arc; "
                "the latter bows north, so its exact minimum angular separation is the endpoint latitude.",
                "model-plane-distance": "The native near-antipodal interior metric differs from the "
                "110-digit Decimal model of exact binary64 angles by more than the comparison limit. "
                "The model uses Cartesian plane distance, verifies interior projection, and evaluates "
                "sin/cos/atan from their Taylor definitions with 128 terms.",
                "model-endpoint-distance": "Native returns zero for an arc one longitude ULP short of "
                "antipodal. The 110-digit model proves the orthogonal projection outside and the first "
                "endpoint nearest; its positive separation follows from the exact binary64 input angles.",
                "model-meridian-distance": "Opposite exact longitudes and positive endpoint latitude sum "
                "define the northern minor meridian. Its interior projection has plane height "
                "cos(query_lat)*sin(query_lon-meridian_lon), evaluated at 120 digits.",
                "model-axis-limit-distance": "For longitude epsilon versus 180 and opposite latitudes phi, "
                "divide the cross product by cos(phi)*sin(epsilon): its direction is "
                "(-sin(phi),-sin(phi)*tan(epsilon/2),cos(phi)). At the authored epsilon<1e-300 degrees "
                "the normal differs from its epsilon-zero limit by less than 1e-301 rad. Projection "
                "has positive y>0.9 and lies strictly in the minor arc. The distance angle differs "
                "from asin(cos(phi)*sin(query_lat)) by less than 1e-300 rad, below the comparison "
                "limit. The 120-digit model supplies the limiting distance."}}


def check(directory=DIRECTORY):
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = load_rows((directory / "rows.jsonl").read_text())
    problems = manifest_cases.problems(manifest, manifest_sets()[DIRECTORY])
    if problems:
        raise ValueError(problems)
    oracle_manifest.check(directory, manifest, rendered=rendered(rows), fields=fields(), capture=sql())
    return len(rows)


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
            parser.error("generate requires --capture and --identity from external native capture")
        identity_manifest = json.loads(args.identity.read_text())
        oracle_manifest.check_identity(identity_manifest["reference"])
        raw = args.capture.read_bytes()
        rows = load_rows(raw.decode())
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        for name, data in {**rendered(rows), "rows.jsonl": raw}.items():
            (DIRECTORY / name).write_bytes(data)
        (DIRECTORY / "manifest.json").write_bytes(oracle_manifest.seal(
            DIRECTORY, {**fields(), "reference": identity_manifest["reference"]}, capture=sql()))
    print(f"spherical arc fixture: {check()} sealed cases checked")


if __name__ == "__main__":
    main()
