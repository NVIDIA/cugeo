#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render authored Point/Polygon inputs and freeze or check external native rows offline."""

import argparse
import json
import math
from pathlib import Path
import re
import struct

import manifest_cases
import oracle_manifest


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "backends/cuda/tests/geometry/fixtures/geography-rings"
AUTHOR = "tools/geography_ring_fixture.py"
DISTANCES = ("sphere_m", "reverse_sphere_m", "spheroid_m", "reverse_spheroid_m")
ALL_DISTANCES = DISTANCES + tuple("reversed_" + key for key in DISTANCES)
OPPOSITE_DISTANCES = tuple("opposite_" + key for key in ALL_DISTANCES)
FAN = "north-hemisphere-fan"
HEMISPHERE_AREA = 2 * math.pi * (6378137 * (1 - 1 / (3 * 298.257223563))) ** 2
EXTERIOR_MODELS = {"separating-hemisphere", "gnomonic-exterior"}
LOCATIONS = {"native", "inside", "outside", "boundary", "unresolved", "antipodal", "collapsed",
             FAN} | EXTERIOR_MODELS


def validate_point(point):
    if (not isinstance(point, list) or len(point) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
            or abs(point[0]) > 180 or abs(point[1]) > 90):
        raise ValueError(f"invalid authored coordinate {point}")


def load_inputs(directory):
    cases = json.loads((directory / "inputs.json").read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected authored Point/Polygon cases")
    ids = []
    for case in cases:
        name = case["id"]
        if not re.fullmatch(r"[a-z0-9-]+", name) or case["expectation"] not in LOCATIONS:
            raise ValueError(f"invalid case ID or expectation: {name}")
        ids.append(name)
        validate_point(case["point"])
        if not case["rings"]:
            raise ValueError(f"missing polygon shell: {name}")
        for ring in case["rings"]:
            if len(ring) < 4 or ring[0] != ring[-1]:
                raise ValueError(f"expected a closed polygon ring: {name}")
            for point in ring:
                validate_point(point)
        if case["expectation"] == "separating-hemisphere":
            verify_hemisphere(case)
        if case["expectation"] == "gnomonic-exterior":
            verify_gnomonic_exterior(case)
        if case["expectation"] == FAN:
            north_fan_location(case)
    if ids != sorted(set(ids)):
        raise ValueError("authored case IDs must be sorted and unique")
    return cases


def vector(point):
    lon, lat = map(math.radians, point)
    return (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))


def verify_hemisphere(case):
    validate_point(case["normal"])
    n = vector(case["normal"])

    def side(point):
        return math.fsum(a * b for a, b in zip(n, vector(point)))

    # Each minor arc between points in the same open hemisphere remains in it.
    # A shell lying in an open hemisphere encloses its smaller region there.
    # The certificate's strict margin dominates coordinate evaluation error.
    if (side(case["point"]) >= -0.001
            or any(side(p) <= 0.001 for ring in case["rings"] for p in ring)):
        raise ValueError(f"{case['id']} does not prove a separating hemisphere")


def verify_gnomonic_exterior(case):
    validate_point(case["normal"])
    n = vector(case["normal"])
    longitude = math.radians(case["normal"][0])
    east = (-math.sin(longitude), math.cos(longitude), 0)
    north = (-n[2]*east[1], n[2]*east[0], n[0]*east[1]-n[1]*east[0])

    def dot(a, b):
        return math.fsum(x*y for x,y in zip(a,b))

    def project(point):
        u = vector(point)
        return dot(east,u)/dot(n,u), dot(north,u)/dot(n,u)

    if any(dot(n,vector(p)) <= 0.01 for ring in case["rings"] for p in ring):
        raise ValueError(f"{case['id']} ring exceeds the projection hemisphere")
    if dot(n,vector(case["point"])) < -0.001:
        return
    if dot(n,vector(case["point"])) <= 0.001:
        raise ValueError(f"{case['id']} query is too close to the projection horizon")
    x, y = project(case["point"])

    def contains(ring):
        projected = [project(p) for p in ring]
        inside = False
        for (ax,ay),(bx,by) in zip(projected,projected[1:]):
            if min(abs(y-ay),abs(y-by)) <= 1e-8:
                raise ValueError(f"{case['id']} ray is too close to a projected vertex")
            if (ay > y) != (by > y):
                crossing = ax+(bx-ax)*(y-ay)/(by-ay)
                if abs(crossing-x) <= 1e-8:
                    raise ValueError(f"{case['id']} query is too close to a projected edge")
                inside ^= x < crossing
        return inside

    shell, *holes = case["rings"]
    if contains(shell) and not any(map(contains, holes)):
        raise ValueError(f"{case['id']} query is inside the independent projected polygon")


def north_fan_location(case):
    # Increasing minor-arc longitude spans tile a fan from the north pole.
    # The latitude and longitude limits keep all edges south of the query.
    if len(case["rings"]) != 1 or abs(case["point"][1]) < 80:
        raise ValueError(f"{case['id']} is outside the north-fan model")
    ring = case["rings"][0]
    spans = [(b[0] - a[0]) % 360 for a, b in zip(ring, ring[1:])]
    if (not all(0 < span < 90 for span in spans) or not math.isclose(math.fsum(spans), 360)
            or any(abs(p[1]) > 60 for p in ring)):
        raise ValueError(f"{case['id']} has no unique north-fan side")
    v = list(map(vector, ring))
    northern_area = math.fsum(
        2*math.atan2(a[0]*b[1]-a[1]*b[0], 1 + a[2] + b[2] + math.fsum(x*y for x,y in zip(a,b)))
        for a,b in zip(v,v[1:]))
    if math.isclose(northern_area, 2*math.pi, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{case['id']} north-fan area is too close to a hemisphere")
    same_side = (case["point"][1] > 0) == (northern_area < 2*math.pi)
    return "inside" if same_side else "outside"


def shape(coords):
    return ",".join(f"{x!r} {y!r}" for x, y in coords)


def render_sql(cases):
    values = []
    for case in cases:
        point = shape([case["point"]])
        rings = ",".join(f"({shape(ring)})" for ring in case["rings"])
        values.append(f"('{case['id']}','SRID=4326;POINT({point})'::geometry,"
                      f"'SRID=4326;POLYGON({rings})'::geometry,"
                      f"{str(case['expectation'] in EXTERIOR_MODELS or case['expectation'] == FAN).lower()},"
                      f"{str(case['expectation'] == FAN).lower()})")
    return ("""-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
CREATE FUNCTION pg_temp.ring_capture(case_id text, p geometry, g geometry, measure_shell boolean,
                                     capture_opposite boolean)
RETURNS json LANGUAGE plpgsql AS $capture$
DECLARE
    a geography;
    b geography;
    reverse_ring geometry := ST_Reverse(g);
    rb geography;
    shell geography;
    opposite_geometry geometry;
    opposite geography;
    input jsonb := jsonb_build_object('id',case_id,'point_ewkb',encode(ST_AsEWKB(p,'NDR'),'hex'),
                                      'polygon_ewkb',encode(ST_AsEWKB(g,'NDR'),'hex'),
                                      'reversed_polygon_ewkb',encode(ST_AsEWKB(reverse_ring,'NDR'),'hex'));
BEGIN
    a := p::geography;
    b := g::geography;
    rb := reverse_ring::geography;
    IF measure_shell THEN
        shell := ST_MakePolygon(ST_ExteriorRing(g))::geography;
        input := input || jsonb_build_object('shell_area_m2',ST_Area(shell,false),
            'reversed_shell_area_m2',ST_Area(ST_Reverse(shell::geometry)::geography,false));
    END IF;
    IF capture_opposite THEN
        opposite_geometry := ST_SetSRID(ST_MakePoint(ST_X(p),-ST_Y(p)),4326);
        opposite := opposite_geometry::geography;
        input := input || jsonb_build_object(
            'opposite_point_ewkb',encode(ST_AsEWKB(opposite_geometry,'NDR'),'hex'),
            'opposite_sphere_m',ST_Distance(opposite,b,false),
            'opposite_reverse_sphere_m',ST_Distance(b,opposite,false),
            'opposite_spheroid_m',ST_Distance(opposite,b,true),
            'opposite_reverse_spheroid_m',ST_Distance(b,opposite,true),
            'opposite_reversed_sphere_m',ST_Distance(opposite,rb,false),
            'opposite_reversed_reverse_sphere_m',ST_Distance(rb,opposite,false),
            'opposite_reversed_spheroid_m',ST_Distance(opposite,rb,true),
            'opposite_reversed_reverse_spheroid_m',ST_Distance(rb,opposite,true));
    END IF;
    RETURN input || jsonb_build_object('sqlstate','00000','sphere_m',ST_Distance(a,b,false),
        'reverse_sphere_m',ST_Distance(b,a,false),'spheroid_m',ST_Distance(a,b,true),
        'reverse_spheroid_m',ST_Distance(b,a,true),'reversed_sphere_m',ST_Distance(a,rb,false),
        'reversed_reverse_sphere_m',ST_Distance(rb,a,false),'reversed_spheroid_m',ST_Distance(a,rb,true),
        'reversed_reverse_spheroid_m',ST_Distance(rb,a,true));
EXCEPTION WHEN OTHERS THEN
    RETURN input || jsonb_build_object('sqlstate',SQLSTATE);
END
$capture$;
WITH authored(id,p,g,measure_shell,capture_opposite) AS (VALUES
""" + ",\n".join(values) + """)
SELECT pg_temp.ring_capture(id,p,g,measure_shell,capture_opposite) FROM authored ORDER BY id COLLATE "C";
""")


def ewkb(family, values):
    return struct.pack("<BII", 1, 0x20000000 | family, 4326) + values


def polygon_ewkb(rings):
    payload = struct.pack("<I", len(rings))
    for ring in rings:
        payload += struct.pack("<I", len(ring))
        payload += b"".join(struct.pack("<dd", *point) for point in ring)
    return ewkb(3, payload)


def distance_values(row, keys):
    values = tuple(row[key] for key in keys)
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"{row['id']} has an invalid native distance")
    return values


def verify_fan_capture(case, row, zero):
    x,y = case["point"]
    expected = north_fan_location(case) == "inside"
    if bytes.fromhex(row["opposite_point_ewkb"]) != ewkb(1, struct.pack("<dd",x,-y)):
        raise ValueError(f"{case['id']} has a different opposite-side Point")
    opposite = distance_values(row, OPPOSITE_DISTANCES)
    for i,(zero_here, other) in enumerate(zip(zero, opposite)):
        if zero_here == expected:
            continue
        reversed_i = (i + len(DISTANCES)) % len(ALL_DISTANCES)
        if not (zero_here and other == 0) and zero[reversed_i] == zero_here:
            raise ValueError(f"{case['id']} native fan mismatch has no opposite-side or reversal witness")


def read_rows(cases, text):
    rows = [json.loads(line) for line in text.splitlines()]
    if [row["id"] for row in rows] != [case["id"] for case in cases]:
        raise ValueError("native rows differ from ordered authored cases")
    for case, row in zip(cases, rows):
        name = case["id"]
        point = ewkb(1, struct.pack("<dd", *case["point"]))
        rings = case["rings"]
        if (bytes.fromhex(row["point_ewkb"]) != point
                or bytes.fromhex(row["polygon_ewkb"]) != polygon_ewkb(rings)
                or bytes.fromhex(row["reversed_polygon_ewkb"]) != polygon_ewkb([ring[::-1] for ring in rings])):
            raise ValueError(f"{name} captured geometry differs from authored EWKB")
        if case["expectation"] == "antipodal":
            if row["sqlstate"] != "XX000" or any(key in row for key in ALL_DISTANCES):
                raise ValueError(f"{name} native antipodal outcome differs")
            continue
        if row["sqlstate"] != "00000":
            raise ValueError(f"{name} unexpected reference SQLSTATE {row['sqlstate']}")
        distances = distance_values(row, ALL_DISTANCES)
        zero = tuple(value == 0 for value in distances)
        if case["expectation"] in ("native", "inside", "outside", "boundary") and len(set(zero)) != 1:
            raise ValueError(f"{name} native modes or operand orders disagree on topology")
        if case["expectation"] in ("inside", "boundary") and not all(zero):
            raise ValueError(f"{name} native reference no longer returns zero")
        if case["expectation"] in ("outside", "collapsed") and any(zero):
            raise ValueError(f"{name} native reference no longer returns positive distance")
        if case["expectation"] in EXTERIOR_MODELS and (all(zero) or not any(zero)):
            raise ValueError(f"{name} native ring-orientation divergence differs")
        if case["expectation"] == FAN:
            verify_fan_capture(case, row, zero)
        if case["expectation"] in EXTERIOR_MODELS or case["expectation"] == FAN:
            area = row["shell_area_m2"]
            if not math.isfinite(area) or area <= 0 or area != row["reversed_shell_area_m2"]:
                raise ValueError(f"{name} native shell area disagrees under ring reversal")
            if case["expectation"] in EXTERIOR_MODELS and area >= HEMISPHERE_AREA:
                raise ValueError(f"{name} native exterior-model area exceeds a hemisphere")
    return rows


def header(cases, rows):
    coordinates = []
    offsets = []
    probes = []
    for case, row in zip(cases, rows):
        start = len(offsets)
        for ring in case["rings"]:
            offsets.append(f"    {len(coordinates)},")
            coordinates.extend(f"    {float(x).hex()},{float(y).hex()},0,0," for x, y in ring)
        x, y = map(float, case["point"])
        expected = case["expectation"]
        if expected == "native":
            expected = "inside" if row["sphere_m"] == 0 else "outside"
        if expected in EXTERIOR_MODELS:
            expected = "outside"
        if expected == FAN:
            expected = north_fan_location(case)
        probes.append(f'    {{"{case["id"]}",{{{x.hex()},{y.hex()}}},'
                      f'{start},{len(case["rings"])},Location::{expected}}},')
    return ("// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "// SPDX-License-Identifier: Apache-2.0\n\n"
            "#pragma once\n\n"
            f"// Generated by {AUTHOR} from authored inputs and sealed rows.\n"
            + "\n".join(["static const double coordinates[] = {", *coordinates, "};",
                         "static const uint64_t offsets[] = {", *offsets, f"    {len(coordinates)}", "};",
                         "static const Probe probes[] = {", *probes, "};", ""])).encode()


def sdk_rows(cases, rows):
    selected = []
    for case, row in zip(cases, rows, strict=True):
        if not case.get("sdk"):
            continue
        point = f'POINT({shape([case["point"]])})'
        polygon = 'POLYGON(' + ','.join(f'({shape(ring)})' for ring in case['rings']) + ')'
        expectation = case['expectation']
        distances = ['REFINE', 'REFINE'] if expectation == 'unresolved' else [
            float(row[key]).hex() for key in ('sphere_m', 'spheroid_m')]
        selected.append('\t'.join([case['id'], point, polygon, row['point_ewkb'], row['polygon_ewkb'], *distances]))
    if not selected:
        raise ValueError('missing SDK topology controls')
    return ('\n'.join(selected) + '\n').encode()


def case_names(cases):
    return [c["id"] for c in cases]


def manifest_sets():
    return {DIRECTORY: {"cases": case_names(load_inputs(DIRECTORY))}}


def fields(cases):
    return {"generator": AUTHOR, "authorship": "cuGeo-authored",
            "cases": case_names(cases),
            "comparison": {"topology": "exact", "scope": "Point in spherical closed shell or holes"},
            "reference_defects": {
                "equal-hemisphere": "Both sides have equal spherical area. Native answers can depend on "
                "ring direction. The smaller-side contract preserves uncertainty.",
                "separating-hemisphere": "Native distance returns zero although a strict separating hemisphere "
                "places the query and the open hemisphere containing the shell on different sides. "
                "Native spherical shell areas in both ring orientations establish the smaller side.",
                "gnomonic-exterior": "An independently projected polygon excludes the query. "
                "Great-circle arcs project to straight segments within the checked open hemisphere.",
                FAN: "Independent spherical triangle areas locate Points on opposite polar sides. "
                "A native mismatch has a paired zero on both sides or a contradictory ring reversal."}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "generate", "check"))
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    cases = load_inputs(DIRECTORY)
    sql = render_sql(cases)
    if args.command == "render":
        print(sql, end="")
        return
    if args.command == "generate":
        if args.capture is None or args.identity is None:
            parser.error("generate requires an external capture and native identity")
        identity = json.loads(args.identity.read_text())
        oracle_manifest.check_identity(identity["reference"])
        capture = args.capture.read_bytes()
        rows = read_rows(cases, capture.decode())
        (DIRECTORY / "rows.jsonl").write_bytes(capture)
        (DIRECTORY / "capture.sql").write_bytes(sql.encode())
        (DIRECTORY / "cases.hpp").write_bytes(header(cases, rows))
        (DIRECTORY / "sdk.tsv").write_bytes(sdk_rows(cases, rows))
        (DIRECTORY / "manifest.json").write_bytes(oracle_manifest.seal(
            DIRECTORY, {**fields(cases), "reference": identity["reference"]}, capture=sql))
    rows = read_rows(cases, (DIRECTORY / "rows.jsonl").read_text())
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    manifest_cases.check(DIRECTORY / "manifest.json", manifest_sets()[DIRECTORY])
    oracle_manifest.check(DIRECTORY, manifest, fields=fields(cases), capture=sql,
                          rendered={"capture.sql": sql.encode(), "cases.hpp": header(cases, rows),
                                    "sdk.tsv": sdk_rows(cases, rows)})
    print(f"spherical ring fixture: {len(rows)} sealed cases checked")


if __name__ == "__main__":
    main()
