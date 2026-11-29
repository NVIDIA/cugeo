#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render authored WGS84 family cases, freeze external native captures, and check them offline."""

import argparse
import itertools
import json
import math
from pathlib import Path
import re
import struct

import manifest_cases
import oracle_manifest


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "tests/fixtures/geography-families"
AUTHOR = "tools/geography_family_fixture.py"
MODES = {"sphere": False, "spheroid": True}


def load_inputs(directory):
    inputs = json.loads((directory / "inputs.json").read_text())
    shapes, radii = inputs["shapes"], inputs["radii_m"]
    if set(s["family"] for s in shapes.values()) != set(range(1, 8)):
        raise ValueError("the family matrix must contain all seven ordinary families")
    if not any(s["ewkb"] is None for s in shapes.values()):
        raise ValueError("native family inputs need a NULL carrier")
    if not any(s["ewkb"] and s["occupied_leaves"] == 0 for s in shapes.values()):
        raise ValueError("native family inputs need an EMPTY geometry")
    for name in (*shapes, *radii):
        if not re.fullmatch(r"[a-z][a-z0-9-]+", name):
            raise ValueError(f"bad family fixture id {name}")
    if not radii or any(type(r) is not int or r < 0 for r in radii.values()) or 0 not in radii.values():
        raise ValueError("the family matrix needs finite integer radii, including zero")
    return shapes, radii


def literal(value):
    return "'" + value.replace("'", "''") + "'"


def render(shapes, radii):
    geometry_values = []
    for name, shape in sorted(shapes.items()):
        encoded = shape["ewkb"]
        if encoded is not None and not re.fullmatch(r"[0-9a-f]+", encoded):
            raise ValueError(f"{name} requires lowercase EWKB hex")
        value = "NULL" if encoded is None else f"ST_GeomFromEWKB(decode('{encoded}','hex'))"
        geometry_values.append(f"({literal(name)},{value}::geography)")
    probes = ["('distance',NULL::float8)"]
    probes.extend(f"({literal(op)},{radius}::float8)" for op, radius in sorted(radii.items()))
    return """-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
CREATE TEMP TABLE authored_shapes(id text PRIMARY KEY, value geography);
INSERT INTO authored_shapes VALUES
""" + ",\n".join(geometry_values) + """;

SELECT jsonb_build_object('record','geometry','id',s.id,'ewkb',encode(s.value::bytea,'hex'),
                          'occupied_leaves',(SELECT count(*) FROM ST_Dump(s.value::geometry) AS d
                                             WHERE NOT ST_IsEmpty(d.geom)))
FROM authored_shapes AS s ORDER BY s.id COLLATE "C";

CREATE FUNCTION pg_temp.capture_pair(a geography,b geography,spheroid boolean,radius double precision)
RETURNS jsonb LANGUAGE plpgsql AS $capture$
BEGIN
    IF radius IS NULL THEN
        RETURN jsonb_build_object('sqlstate','00000','value',ST_Distance(a,b,spheroid));
    END IF;
    RETURN jsonb_build_object('sqlstate','00000','value',ST_DWithin(a,b,radius,spheroid));
EXCEPTION WHEN OTHERS THEN
    RETURN jsonb_build_object('sqlstate',SQLSTATE,'value',NULL);
END
$capture$;

WITH modes(id,spheroid) AS (VALUES ('sphere',false),('spheroid',true)),
     operations(id,radius) AS (VALUES """ + ",".join(probes) + """)
SELECT jsonb_build_object('record','pair','left',a.id,'right',b.id,'mode',m.id,'operation',o.id,
                          'radius_m',o.radius,'outcome',pg_temp.capture_pair(a.value,b.value,m.spheroid,o.radius))
FROM authored_shapes AS a CROSS JOIN authored_shapes AS b CROSS JOIN modes AS m
CROSS JOIN operations AS o
ORDER BY a.id COLLATE "C", b.id COLLATE "C", m.id COLLATE "C", o.id COLLATE "C";
"""


def keys(shapes, radii):
    return list(itertools.product(sorted(shapes), sorted(shapes), sorted(MODES),
                                  sorted({"distance", *radii})))


def validate_geometry(row, shape):
    if row["occupied_leaves"] != shape["occupied_leaves"]:
        raise ValueError(f"{row['id']} native occupied leaves differ from the authored input")
    encoded = row["ewkb"]
    if shape["ewkb"] is None:
        if encoded is not None:
            raise ValueError(f"{row['id']} has a native NULL payload")
        return
    if not isinstance(encoded, str):
        raise ValueError(f"{row['id']} has no native non-NULL payload")
    data = bytes.fromhex(encoded)
    if data != bytes.fromhex(shape["ewkb"]):
        raise ValueError(f"{row['id']} native EWKB differs from the authored input")
    if len(data) < 9 or data[0] not in (0, 1):
        raise ValueError(f"{row['id']} malformed EWKB header")
    order = "<" if data[0] == 1 else ">"
    kind, srid = struct.unpack_from(order + "II", data, 1)
    if kind != 0x20000000 | shape["family"] or srid != 4326:
        raise ValueError(f"{row['id']} native type or SRID differs from the authored input")


def validate_pair(row, expected, radii):
    if tuple(row[f] for f in ("left", "right", "mode", "operation")) != expected:
        raise ValueError(f"expected native pair {expected}")
    operation = row["operation"]
    if row["radius_m"] != radii.get(operation):
        raise ValueError(f"{expected} has a different radius")
    outcome = row["outcome"]
    code, value = outcome["sqlstate"], outcome["value"]
    if not re.fullmatch(r"[0-9A-Z]{5}", code):
        raise ValueError(f"{expected} has a malformed SQLSTATE")
    if code != "00000" and value is not None:
        raise ValueError(f"{expected} returned both an error and a value")
    if value is not None:
        if operation == "distance" and (type(value) not in (float, int) or not math.isfinite(value) or value < 0):
            raise ValueError(f"{expected} has an invalid distance")
        if operation != "distance" and type(value) is not bool:
            raise ValueError(f"{expected} has an invalid predicate value")


def verify_rows(shapes, radii, text):
    records = [json.loads(line) for line in text.splitlines()]
    geometries = records[:len(shapes)]
    if [row["id"] for row in geometries] != sorted(shapes):
        raise ValueError("native geometry rows differ from the authored inputs")
    for row in geometries:
        if row["record"] != "geometry":
            raise ValueError("expected a native geometry record")
        validate_geometry(row, shapes[row["id"]])
    cases = keys(shapes, radii)
    pairs = records[len(shapes):]
    if len(pairs) != len(cases):
        raise ValueError("native result matrix differs from authored case count")
    for row, key in zip(pairs, cases):
        if row["record"] != "pair":
            raise ValueError("expected a native pair record")
        validate_pair(row, key, radii)
    return len(pairs)


def case_names(shapes, radii):
    return ["/".join(key) for key in keys(shapes, radii)]


def manifest_sets():
    return {DIRECTORY: {"cases": case_names(*load_inputs(DIRECTORY))}}


def fields(shapes, radii):
    return {"generator": AUTHOR, "authorship": "cuGeo-authored",
            "cases": case_names(shapes, radii),
            "comparison": {"scope": "raw native geography values and SQLSTATEs in both operand orders",
                           "distances": "meters for WGS84, both modes",
                           "radii_m": radii}}


def witness_cases(inputs):
    query, north, east, connector = (inputs[key] for key in ("query", "north", "east", "connector"))
    pack_point = lambda point: struct.pack("<dd", *point)

    def header(family, root=True):
        if root:
            return struct.pack("<BII", 1, 0x20000000 | family, 4326)
        return struct.pack("<BI", 1, family)

    def line(points, root=True):
        return header(2, root) + struct.pack("<I", len(points)) + b"".join(map(pack_point, points))

    point = header(1) + pack_point(query)
    multi = header(5) + struct.pack("<I", 2) + line(north, False) + line(east, False)
    paths = {"line": line([*north, *connector, *east]), "multi": multi,
             "north": line(north), "east": line(east)}
    return point, paths


def witness_sql(inputs):
    point, paths = witness_cases(inputs)
    radius = inputs["radius_m"]

    def geog(ewkb):
        return f"ST_GeogFromWKB(decode('{ewkb.hex()}','hex'))"

    p, m = geog(point), geog(paths["multi"])
    values = ",\n".join(f"('{name}',{p},{geog(wkb)})" for name, wkb in paths.items())
    emit = """jsonb_build_object('id',id,'left_ewkb',encode(a::bytea,'hex'),
                   'right_ewkb',encode(b::bytea,'hex'),
                   'sphere_m',ST_Distance(a,b,false),'spheroid_m',ST_Distance(a,b,true),
                   'forward',ST_DWithin(a,b,{radius},true),'reverse',ST_DWithin(b,a,{radius},true))"""
    return f"""-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
SELECT {emit.format(radius=radius)}
FROM (VALUES ('literal',{p},{m})) AS v(id,a,b);

CREATE TEMP TABLE authored_witnesses(id text, a geography, b geography);
INSERT INTO authored_witnesses VALUES
{values};

SELECT {emit.format(radius=radius)}
FROM authored_witnesses ORDER BY id COLLATE "C";

SELECT {emit.format(radius=radius)}
FROM (SELECT 'single-row' AS id,a,b FROM authored_witnesses WHERE id='multi') AS v;
"""


def witness_bounds(inputs):
    lon, lat = inputs["query"]
    north, east = inputs["north"], inputs["east"]
    near, far = north
    other, endpoint = east
    radius = inputs["radius_m"]
    if not (type(radius) is int and radius > 0 and lon == near[0]
            and 0 < other[1] < endpoint[1] == lat < near[1] == far[1] < 90
            and 0 < abs(endpoint[0] - lon) < 180 and other[0] == endpoint[0]
            and 0 < abs(far[0] - near[0]) < 90):
        raise ValueError("authored witness does not satisfy the meridian and arc assumptions")

    def unit(point):
        x, y = map(math.radians, point)
        return math.cos(y) * math.cos(x), math.cos(y) * math.sin(x), math.sin(y)

    q, n, e = map(unit, (inputs["query"], near, endpoint))
    a, flattening = 6378137, 1 / 298.257223563
    e_squared = flattening * (2 - flattening)
    mean_radius = a * (1 - flattening / 3)
    scores = []
    for vertex, opposite in ((n, unit(far)), (e, unit(other))):
        step = math.fsum(u * v for u, v in zip(vertex, opposite))
        score = math.fsum(u * v for u, v in zip(q, vertex))
        forward = math.fsum(u * v for u, v in zip(q, opposite))
        # Along a short minor arc the cosine with q cannot increase from
        # a positive starting value and a strictly negative initial derivative.
        if not (0 < step < 1 and 0 < score < 1 and forward - score * step < -1e-13):
            raise ValueError("spherical witness endpoint is not certified")
        scores.append(mean_radius * math.acos(score))
    north_score, east_score = scores
    if not radius < east_score - 0.001 < north_score - 0.002:
        raise ValueError("witness does not have a distinct spherical winner above the radius")

    def meridian(latitude):
        return a * (1 - e_squared) / (1 - e_squared * math.sin(latitude) ** 2) ** 1.5

    low_lat, high_lat = map(math.radians, (lat, near[1]))
    # The northern minor arc never goes below the latitude of its endpoints.
    # The meridian integral is monotone in latitude and is achieved at near.
    lower = (high_lat - low_lat) * meridian(low_lat) - 0.001
    upper = (high_lat - low_lat) * meridian(high_lat) + 0.001
    cap = math.radians(11)
    if (cap - low_lat) * meridian(0) <= upper or (cap + low_lat) * meridian(0) <= upper:
        raise ValueError("a shorter geodesic could escape the certified latitude cap")
    # A shortest competing path stays in the cap. Its length is at least the
    # smallest longitude scale in the cap times its required longitude change.
    east_lower = (a * math.cos(cap) / math.sqrt(1 - e_squared * math.sin(cap) ** 2)
                  * math.radians(abs(endpoint[0] - lon)) - 0.001)
    if not 0 < lower < upper < min(radius, east_lower):
        raise ValueError("ellipsoidal minimum is not certified inside the radius on the north arc")
    return lower, upper, east_score, north_score


def verify_witness(inputs, text):
    point, paths = witness_cases(inputs)
    lower, upper, east_score, north_score = witness_bounds(inputs)
    cases = [("literal", paths["multi"], True), ("east", paths["east"], False),
             ("line", paths["line"], False), ("multi", paths["multi"], False),
             ("north", paths["north"], True), ("single-row", paths["multi"], True)]
    records = [json.loads(line) for line in text.splitlines()]
    if len(records) != len(cases):
        raise ValueError("native shape witness count differs from the authored queries")
    distances = {}
    for row, (name, shape, expected) in zip(records, cases):
        if row["id"] != name or row["left_ewkb"] != point.hex() or row["right_ewkb"] != shape.hex():
            raise ValueError(f"{name} native shape witness does not use the authored bytes")
        if row["forward"] is not expected or row["reverse"] is not expected:
            raise ValueError(f"{name} does not reproduce the native query-dependent predicate")
        sphere, spheroid = row["sphere_m"], row["spheroid_m"]
        target = north_score if name == "north" else east_score
        if (type(sphere) not in (int, float) or type(spheroid) not in (int, float)
                or not math.isfinite(sphere) or not math.isfinite(spheroid)
                or abs(sphere - target) > 0.001):
            raise ValueError(f"{name} has a wrong native shape distance witness")
        distances[name] = spheroid
    if not (lower <= distances["north"] <= upper < inputs["radius_m"] < distances["east"]
            and all(distances[name] == distances["east"] for name in ("multi", "line", "literal", "single-row"))):
        raise ValueError("native spheroidal Distance does not reproduce the unique-winner contradiction")
    return len(records)


def verify_minima(shapes, text):
    records = [json.loads(line) for line in text.splitlines()]
    pairs = list(itertools.product(sorted(shapes), repeat=2))
    if len(records) != len(pairs):
        raise ValueError("independent minimum matrix differs from the authored pair count")
    distances = {}
    major, flattening = 6378137, 1 / 298.257223563
    minor = major * (1 - flattening)
    mean = (2 * major + minor) / 3
    minimum_scale = minor**2 / (major * mean)
    maximum_scale = major**2 / (minor * mean)
    for row, (left, right) in zip(records, pairs):
        if (row["left"], row["right"]) != (left, right):
            raise ValueError(f"expected independent minimum for {left}/{right}")
        sphere, spheroid = row["sphere_m"], row["spheroid_m"]
        empty = any(shapes[name]["occupied_leaves"] == 0 for name in (left, right))
        if empty:
            if sphere is not None or spheroid is not None:
                raise ValueError(f"{left}/{right} lacks an occupied pair")
        else:
            if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in (sphere, spheroid)):
                raise ValueError(f"{left}/{right} has an invalid independent minimum")
            if (sphere == 0) != (spheroid == 0) or (left == right and sphere != 0):
                raise ValueError(f"{left}/{right} violates the common zero-distance topology")
            if not sphere * minimum_scale - 0.000001 <= spheroid <= sphere * maximum_scale + 0.000001:
                raise ValueError(f"{left}/{right} violates the WGS84 metric scale bounds")
        distances[left, right] = sphere, spheroid
    for first, last in pairs:
        if distances[first, last] != distances[last, first]:
            raise ValueError(f"{first}/{last} violates distance symmetry")
    for other in shapes:
        if not distances[other, "collection-empty-first"] == distances[other, "collection-empty-last"] == distances[other, "point-member"]:
            raise ValueError(f"{other} disagrees on the Point represented by the two collections")
    hole_minimum = 110591.22875132039
    if abs(distances["point", "polygon"][1] - hole_minimum) > 0.000001:
        raise ValueError("hole distance disagrees with the independent meridian minimum")
    return len(records)


def adjacent_radii(witness):
    import mpmath as mp
    from point_threshold_model import ellipsoid

    witness_bounds(witness)
    with mp.workdps(140):
        lo, hi = ellipsoid(tuple(witness["query"]), tuple(witness["north"][0]))
        upper = float(hi)
        if mp.mpf(upper) < hi:
            upper = math.nextafter(upper, math.inf)
        lower = math.nextafter(upper, -math.inf)
        if not mp.mpf(lower) < lo <= hi <= mp.mpf(upper):
            raise ValueError("independent meridian enclosure straddles an adjacent radius")
    return (lower, upper)


def adjacent_sql(witness):
    point, paths = witness_cases(witness)
    left, right = point.hex(), paths["multi"].hex()
    values = ", ".join(f"({i},'{radius}'::double precision)" for i, radius in enumerate(adjacent_radii(witness)))
    return f"""
WITH authored(ordinal,r) AS (VALUES {values}),
     geometry AS (SELECT ST_GeogFromWKB(decode('{left}','hex')) AS a,
                         ST_GeogFromWKB(decode('{right}','hex')) AS b)
SELECT jsonb_build_array(ordinal,encode(a::bytea,'hex'),encode(b::bytea,'hex'),
                        encode(float8send(r),'hex'),ST_DWithin(a,b,r,true),ST_DWithin(b,a,r,true))
FROM authored CROSS JOIN geometry ORDER BY ordinal;
"""


def verify_adjacent(witness, raw):
    point, paths = witness_cases(witness)
    radii = adjacent_radii(witness)
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != len(radii):
        raise ValueError("wrong native adjacent-radius count")
    for i, (radius, row) in enumerate(zip(radii, rows, strict=True)):
        expected = [i, point.hex(), paths["multi"].hex(), struct.pack(">d", radius).hex()]
        if row[:4] != expected or len(row) != 6 or any(type(value) is not bool for value in row[4:]):
            raise ValueError(f"native adjacent-radius inputs or outcomes differ at row {i}")


def sdk_rows(shapes, minima_text, witness_text, witness_inputs):
    distances = [json.loads(line) for line in minima_text.splitlines()]
    witness = json.loads(witness_text.splitlines()[0])
    sources = {name: row["ewkb"] for name, row in shapes.items()}
    sources["witness-point"] = witness["left_ewkb"]
    sources["witness-multiline"] = witness["right_ewkb"]
    for left, right in [("witness-point", "witness-multiline"), ("witness-multiline", "witness-point")]:
        distances.append({"left": left, "right": right, "sphere_m": witness["sphere_m"],
                          "spheroid_m": 15928.1086743011773})
    rows = ["# Type, geometry or pair names, captured WKB or mathematical minimum in meters"]
    rows.extend("\t".join(["shape", name, value or "NULL"]) for name, value in sorted(sources.items()))
    for row in distances:
        values = [row["sphere_m"], row["spheroid_m"]]
        text = ["NULL" if value is None else float(value).hex() for value in values]
        rows.append("\t".join(["pair", row["left"], row["right"], *text]))
    for radius, inside in zip(adjacent_radii(witness_inputs), (False, True), strict=True):
        for left, right in [("witness-point", "witness-multiline"), ("witness-multiline", "witness-point")]:
            rows.append("\t".join(["radius", left, right, radius.hex(), str(int(inside))]))
    return ("\n".join(rows) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "render-shape-witness", "render-adjacent", "generate", "check"))
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--shape-witness-capture", type=Path)
    parser.add_argument("--independent-minima", type=Path)
    parser.add_argument("--adjacent-capture", type=Path)
    args = parser.parse_args()
    shapes, radii = load_inputs(DIRECTORY)
    sql, metadata = render(shapes, radii), fields(shapes, radii)
    witness = json.loads((DIRECTORY / "shape-witness-inputs.json").read_text())
    witness_capture = witness_sql(witness)
    adjacent_capture = adjacent_sql(witness)
    metadata["shape_witness"] = {"radius_m": witness["radius_m"],
                                 "contexts": ["literal", "full-scan", "single-row"],
                                 "independent_minimum_within_radius": True,
                                 "adjacent_binary64_radii": [radius.hex() for radius in adjacent_radii(witness)]}
    metadata["independent_minima"] = {
        "interpolation": "minor great-circle arcs in WGS84 geodetic coordinates",
        "spheroid": "minimum geodesic distance over the full represented sets",
        "numerical_model": "PyProj 3.8.0 / PROJ 9.8.1 inverse, SciPy 1.18.1 multistart interval sampling and minimization",
        "analytic_model": "spherical topology, occupied-set identity and WGS84 meridian integrals",
        "case_count": len(shapes) ** 2,
    }
    if args.command == "render":
        print(sql, end="")
        return
    if args.command == "render-shape-witness":
        print(witness_capture, end="")
        return
    if args.command == "render-adjacent":
        print(adjacent_capture, end="")
        return
    if args.command == "generate":
        if any(value is None for value in (args.capture, args.identity, args.shape_witness_capture,
                                            args.independent_minima, args.adjacent_capture)):
            parser.error("generate requires external native captures, identity, and independent minima")
        identity = json.loads(args.identity.read_text())
        oracle_manifest.check_identity(identity["reference"])
        capture = args.capture.read_bytes()
        verify_rows(shapes, radii, capture.decode())
        witness_rows = args.shape_witness_capture.read_bytes()
        verify_witness(witness, witness_rows.decode())
        adjacent = args.adjacent_capture.read_bytes()
        verify_adjacent(witness, adjacent.decode())
        minima = args.independent_minima.read_bytes()
        verify_minima(shapes, minima.decode())
        (DIRECTORY / "rows.jsonl").write_bytes(capture)
        (DIRECTORY / "shape-witness-rows.jsonl").write_bytes(witness_rows)
        (DIRECTORY / "independent-minima.jsonl").write_bytes(minima)
        (DIRECTORY / "shape-witness-adjacent.jsonl").write_bytes(adjacent)
        (DIRECTORY / "shape-witness-adjacent.sql").write_text(adjacent_capture)
        (DIRECTORY / "sdk.tsv").write_bytes(sdk_rows(shapes, minima.decode(), witness_rows.decode(), witness))
        (DIRECTORY / "shape-witness.sql").write_text(witness_capture)
        (DIRECTORY / "capture.sql").write_text(sql)
        (DIRECTORY / "manifest.json").write_bytes(oracle_manifest.seal(
            DIRECTORY, {**metadata, "reference": identity["reference"]}, capture=sql))
    sealed = json.loads((DIRECTORY / "manifest.json").read_text())
    count = verify_rows(shapes, radii, (DIRECTORY / "rows.jsonl").read_text())
    minima_count = verify_minima(shapes, (DIRECTORY / "independent-minima.jsonl").read_text())
    witnesses = verify_witness(witness, (DIRECTORY / "shape-witness-rows.jsonl").read_text())
    verify_adjacent(witness, (DIRECTORY / "shape-witness-adjacent.jsonl").read_text())
    manifest_cases.check(DIRECTORY / "manifest.json", manifest_sets()[DIRECTORY])
    oracle_manifest.check(DIRECTORY, sealed, fields=metadata, capture=sql,
                          rendered={"capture.sql": sql.encode(), "shape-witness.sql": witness_capture.encode(),
                                    "shape-witness-adjacent.sql": adjacent_capture.encode(),
                                    "sdk.tsv": sdk_rows(shapes, (DIRECTORY / "independent-minima.jsonl").read_text(),
                                                        (DIRECTORY / "shape-witness-rows.jsonl").read_text(), witness)})
    print(f"WGS84 geography family fixture: {len(shapes)} geometries, {count} ordered results, "
          f"{witnesses} native shape witness rows, {minima_count} independent minima")


if __name__ == "__main__":
    main()
