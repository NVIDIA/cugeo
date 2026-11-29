# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline renderer and check for cuGeo-authored WGS84 Point oracle data.

`inputs` and `capture` print deterministic source data and SQL; `boundaries`
prints SQL using adjacent binary64 radii from frozen base answers. `check`
checks the sealed fixture, regenerated inputs/SQL, and complete outcome rows.
This tool reads files only and never invokes a reference engine.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct

import oracle_manifest

DIRECTORY = Path(__file__).resolve().parents[1] / "tests/fixtures/geography-point"
SDK_FIXTURE = DIRECTORY.parents[2] / "backends/cuda/tests/sdk/point_geography.tsv"
SDK_WITHIN_FIXTURE = SDK_FIXTURE.with_name("point_geography_within.tsv")
HEADER = """-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
\\set ON_ERROR_STOP on
\\set QUIET on
SET extra_float_digits = 3;
SET client_min_messages = error;
SET standard_conforming_strings = on;
CREATE OR REPLACE FUNCTION pg_temp.capture_point(statement text) RETURNS jsonb
LANGUAGE plpgsql AS $capture$
DECLARE answer jsonb;
BEGIN
  EXECUTE 'SELECT to_jsonb(r) FROM (' || statement || ') r' INTO STRICT answer;
  RETURN jsonb_build_object('sqlstate', '00000', 'row', answer);
EXCEPTION WHEN OTHERS THEN
  RETURN jsonb_build_object('sqlstate', SQLSTATE, 'message', SQLERRM);
END
$capture$;
"""


def distance_sweep() -> list[dict]:
    pairs = []

    def add(group, left, right, **facts):
        pairs.append({"id": f"{group}-{len(pairs):03}", "group": group,
                      "left": f"POINT({left[0]!r} {left[1]!r})",
                      "right": f"POINT({right[0]!r} {right[1]!r})", **facts})

    scales = [float(f"{mantissa}e{exponent}") for exponent in range(-9, 0) for mantissa in (1, 2, 5)] + [1.0]
    for latitude, longitude_scale in ((-75.0, 4.0), (0.0, 1.0), (45.0, 1.5), (75.0, 4.0)):
        for east, north in ((0.0, 1.0), (1.0, 0.0), (0.6, 0.8), (-0.8, 0.6)):
            for meters in scales:
                degrees = meters / 111320.0
                add("near-coincident", (0.0, latitude),
                    (degrees * east * longitude_scale, latitude + degrees * north), approximate_m=meters)
    for longitude, latitude in ((0.0, 0.0), (21.0, 37.0), (-70.0, -68.0)):
        for exponent in (-12, -9, -6, -3, -1):
            epsilon = float(f"1e{exponent}")
            opposite = longitude - 180 + epsilon if longitude >= 0 else longitude + 180 - epsilon
            add("near-antipodal", (longitude, latitude), (opposite, -latitude + epsilon))
    for latitude in (0.0, 45.0, 89.999999, 90.0):
        for longitude in (0.0, 0.1, 90.0, 179.4, 179.999999, 180.0):
            for other_latitude in (latitude, -latitude):
                add("symmetric", (0.0, latitude), (longitude, other_latitude))
    polar_latitudes = [90 - epsilon for epsilon in (1e-2, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11)]
    polar_latitudes += [math.nextafter(90.0, 0.0), 90.0]
    for sign in (-1, 1):
        for latitude in polar_latitudes:
            for other in polar_latitudes:
                if latitude == other:
                    continue
                for longitude in (0.0, 37.0, 179.9):
                    add("asymmetric-polar", (0.0, sign * latitude), (longitude, sign * other))
    add("asymmetric-polar", (37.717, -89.99999982), (-167.734, -89.99999999956))
    tiny_latitudes = [2.0 ** -49, 2.0 ** -50, math.nextafter(2.0 ** -50, 0.0)]
    tiny_latitudes += [10.0 ** exponent for exponent in (-16, -17, -20, -30, -100, -160, -200, -300)]
    tiny_latitudes += [math.nextafter(0.0, 1.0)]
    for latitude in tiny_latitudes:
        for longitude in (0.1, 90.0, 170.0, 179.39, 179.9, 180.0):
            for left, right in ((latitude, -latitude), (-latitude, 2 * latitude), (latitude, 1.0)):
                add("tiny-latitude", (0.0, left), (longitude, right))
    equatorial_limit = 180 * (1 - 1 / 298.257223563)
    for longitude in (179.39, math.nextafter(equatorial_limit, 0.0), equatorial_limit,
                      math.nextafter(equatorial_limit, 180.0), equatorial_limit + 1e-9,
                      179.4, 179.9, 179.999999, 180.0):
        add("equatorial-antipodal", (0.0, 0.0), (longitude, 0.0))
    return pairs


def source() -> dict:
    pairs = [
        ("coincident", "POINT(0 0)", "POINT(0 0)"),
        ("signed-zero", "POINT(-0 -0)", "POINT(0 0)"),
        ("equator", "POINT(0 0)", "POINT(1 0)"),
        ("meridian", "POINT(0 0)", "POINT(0 1)"),
        ("sphere-rounded", "POINT(0 0)", "POINT(0.1 0.05)"),
        ("spheroid-rounded", "POINT(0 0)", "POINT(0.2 0.1)"),
        ("dateline", "POINT(179.9999 20)", "POINT(-179.9999 20)"),
        ("dateline-equal", "POINT(-180 0)", "POINT(180 0)"),
        ("north-pole", "POINT(0 90)", "POINT(137 90)"),
        ("south-pole", "POINT(-30 -90)", "POINT(120 -90)"),
        ("near-pole", "POINT(0 89.999999)", "POINT(179 89.999999)"),
        ("poles", "POINT(45 90)", "POINT(-150 -90)"),
        ("antipodal", "POINT(0 0)", "POINT(180 0)"),
        ("antipodal-oblique", "POINT(21 37)", "POINT(-159 -37)"),
        ("near-antipodal", "POINT(0 0)", "POINT(179.999999 0.000001)"),
        ("near-antipodal-oblique", "POINT(21 37)", "POINT(-158.999999 -37.000001)"),
        ("short", "POINT(1 2)", "POINT(1.000000000001 2.000000000001)"),
        ("subnormal", "POINT(0 0)", "POINT(5e-324 0)"),
        ("wrap", "POINT(540 100)", "POINT(-180 80)"),
        ("z", "POINT Z(10 20 100)", "POINT Z(10.01 20.01 -900)"),
        ("m", "POINT M(10 20 100)", "POINT M(10.01 20.01 -900)"),
        ("zm", "POINT ZM(10 20 100 7)", "POINT ZM(10.01 20.01 -900 8)"),
        ("empty-left", "POINT EMPTY", "POINT(1 2)"),
        ("empty-both", "POINT EMPTY", "POINT EMPTY"),
        ("null-left", None, "POINT(1 2)"),
        ("null-empty", None, "POINT EMPTY"),
        ("null-both", None, None),
    ]
    state = 0x435547454F
    for i in range(24):
        coordinates = []
        for bound, offset in ((360, 180), (180, 90)) * 2:
            state = (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)
            coordinates.append((state >> 24) % (bound * 1000000) / 1000000 - offset)
        x, y, u, v = coordinates
        pairs.append((f"global-{i:02}", f"POINT({x!r} {y!r})", f"POINT({u!r} {v!r})"))
    casts = [
        "POINT(0 0)", "SRID=0;POINT(1 2)", "SRID=4326;POINT(-0 -0)",
        "SRID=4326;POINT(181 91)", "SRID=4326;POINT(-541 -271)",
        "SRID=4326;POINT(1e20 1e20)", "SRID=4326;POINT(NaN 0)",
        "SRID=4326;POINT(0 NaN)", "SRID=4326;POINT(Infinity 0)",
        "SRID=4326;POINT(0 -Infinity)", "SRID=4326;POINT EMPTY",
        "SRID=4269;POINT(1 2)", "SRID=3857;POINT(1 2)",
    ]
    return {"pairs": [{"id": i, "left": a, "right": b} for i, a, b in pairs], "casts": casts,
            "distance_sweep": distance_sweep(),
            "sphere_transition_radii_m": ["12431.986590173536", "12431.986590173537", "12431.98659017354"]}


def literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def geography(value: str | None) -> str:
    return "NULL::geography" if value is None else f"{literal('SRID=4326;' + value)}::geography"


def distance_query(a: str, b: str, mode: str) -> str:
    return (f"SELECT d AS distance_m, encode(float8send(d), 'hex') AS distance_bits, "
            f"pg_typeof(d)::text AS result_type FROM (SELECT ST_Distance({a},{b}{mode}) d) s")


@dataclass(frozen=True)
class CaptureCase:
    name: str
    sql: str
    radius_bits: str | None = None


def within_case(name: str, a: str, b: str, radius: str, mode: str) -> CaptureCase:
    sql = (f"SELECT r AS radius_m, encode(float8send(r), 'hex') AS radius_bits, "
           f"ST_DWithin({a},{b},r{mode}) AS within FROM (SELECT {radius}::float8 r) s")
    bits = None if radius == "NULL" else struct.pack(">d", float(radius.strip("'"))).hex()
    return CaptureCase(name, sql, bits)


def base_cases() -> list[CaptureCase]:
    cases = []
    for pair in source()["pairs"]:
        for order, a, b in (("lr", pair["left"], pair["right"]), ("rl", pair["right"], pair["left"])):
            a, b = geography(a), geography(b)
            for mode, argument in (("default", ""), ("sphere", ",false"), ("spheroid", ",true")):
                prefix = f"{pair['id']}/{order}/{mode}"
                cases.append(CaptureCase(prefix + "/distance", distance_query(a, b, argument)))
                for name, radius in (("zero", "0"), ("global", "20040000")):
                    cases.append(within_case(prefix + "/" + name, a, b, radius, argument))
    a, b = geography("POINT(0 0)"), geography("POINT(0.1 0.05)")
    for pair in source()["pairs"][:1] + source()["pairs"][22:27]:
        for mode, argument in (("sphere", ",false"), ("spheroid", ",true")):
            for radius in ("'-1'", "'-0'", "'NaN'", "'Infinity'", "'-Infinity'", "NULL", "'5e-324'"):
                cases.append(within_case(f"radius/{pair['id']}/{mode}/{radius}", geography(pair["left"]),
                                         geography(pair["right"]), radius, argument))
    for i, value in enumerate(source()["casts"]):
        g = literal(value) + "::geometry::geography"
        cases.append(CaptureCase(f"cast/{i}", f"SELECT ST_SRID(g) AS srid, ST_AsEWKT(g::geometry) AS ewkt, "
                      f"encode(ST_AsEWKB(g::geometry),'hex') AS ewkb FROM (SELECT {g} g) s"))
    other = "'SRID=4269;POINT(1 2)'::geography"
    for name, left, right in (("mixed", a, other), ("mixed-empty", geography("POINT EMPTY"), other),
                               ("mixed-null", "NULL::geography", other)):
        cases.append(CaptureCase(name + "/distance", distance_query(left, right, "")))
        for radius in ("0", "-1", "NULL"):
            cases.append(within_case(name + "/" + radius, left, right, radius, ""))
    cases += [
        CaptureCase("null-mode/distance", distance_query(a, b, ",NULL::boolean")),
        within_case("null-mode/within", a, b, "1", ",NULL::boolean"),
        CaptureCase("signature/distance", "SELECT pg_get_function_arguments(p.oid) AS arguments, "
         "pg_get_function_result(p.oid) AS result, p.proisstrict AS strict FROM pg_proc p "
         "WHERE p.oid='st_distance(geography,geography,boolean)'::regprocedure"),
        CaptureCase("signature/within", "SELECT pg_get_function_arguments(p.oid) AS arguments, "
         "pg_get_function_result(p.oid) AS result, p.proisstrict AS strict FROM pg_proc p "
         "WHERE p.oid='st_dwithin(geography,geography,double precision,boolean)'::regprocedure"),
    ]
    for pair in source()["distance_sweep"]:
        for order, a, b in (("lr", pair["left"], pair["right"]), ("rl", pair["right"], pair["left"])):
            for mode, argument in (("sphere", ",false"), ("spheroid", ",true")):
                cases.append(CaptureCase(f"sweep/{pair['id']}/{order}/{mode}/distance",
                              distance_query(geography(a), geography(b), argument)))
    return cases


def render(cases: list[CaptureCase]) -> str:
    return HEADER + "".join(f"SELECT jsonb_build_object('id',{literal(case.name)}) || "
                            f"pg_temp.capture_point({literal(case.sql)});\n" for case in cases)


def float8_matches(value, bits) -> bool:
    if bits is None:
        return value is None
    if not isinstance(bits, str) or not re.fullmatch("[0-9a-f]{16}", bits):
        return False
    decoded = struct.unpack(">d", bytes.fromhex(bits))[0]
    if math.isfinite(decoded):
        return type(value) in (int, float) and value == decoded
    if math.isnan(decoded):
        return value == "NaN"
    return value == ("Infinity" if decoded > 0 else "-Infinity")


def checked_result(case: CaptureCase, value: dict) -> bool:
    name = case.name
    if name.startswith("cast/"):
        if set(value) != {"srid", "ewkt", "ewkb"}:
            return False
        srid, ewkt, ewkb = value["srid"], value["ewkt"], value["ewkb"]
        if (type(srid) is not int or srid <= 0 or not isinstance(ewkt, str)
                or not isinstance(ewkb, str) or not re.fullmatch("(00|01)[0-9a-f]{48}", ewkb)):
            return False
        data = bytes.fromhex(ewkb)
        order = "<" if data[0] == 1 else ">"
        kind, binary_srid, x, y = struct.unpack(order + "IIdd", data[1:])
        if kind != 0x20000001 or binary_srid != srid:
            return False
        if math.isnan(x) and math.isnan(y):
            return ewkt == f"SRID={srid};POINT EMPTY"
        number = r"(?:-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|NaN)"
        match = re.fullmatch(rf"SRID={srid};POINT\(({number}) ({number})\)", ewkt)
        if match is None:
            return False
        return all(observed == recorded or (math.isnan(observed) and math.isnan(recorded))
                   for observed, recorded in zip(map(float, match.groups()), (x, y), strict=True))
    if name.startswith("signature/"):
        expected = "double precision" if name.endswith("/distance") else "boolean"
        return (set(value) == {"arguments", "result", "strict"} and value["result"] == expected
                and isinstance(value["arguments"], str) and bool(value["arguments"].strip())
                and type(value["strict"]) is bool)
    if name.endswith("/distance"):
        return (set(value) == {"distance_m", "distance_bits", "result_type"}
                and value["result_type"] == "double precision"
                and float8_matches(value["distance_m"], value["distance_bits"]))
    return (set(value) == {"radius_m", "radius_bits", "within"}
            and value["radius_bits"] == case.radius_bits
            and float8_matches(value["radius_m"], value["radius_bits"])
            and (value["within"] is None or type(value["within"]) is bool))


def outcomes(path: Path, cases: list[CaptureCase]) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if any(not isinstance(row, dict) for row in rows) or [row.get("id") for row in rows] != [case.name for case in cases]:
        raise ValueError(f"{path.name}: missing, reordered or duplicate outcomes")
    for case, row in zip(cases, rows, strict=True):
        name, state = case.name, row.get("sqlstate")
        if not isinstance(state, str) or not re.fullmatch("[0-9A-Z]{5}", state):
            raise ValueError(f"{name}: missing or malformed SQLSTATE")
        if state == "00000":
            if set(row) != {"id", "sqlstate", "row"} or not isinstance(row["row"], dict):
                raise ValueError(f"{name}: malformed successful outcome")
            if not checked_result(case, row["row"]):
                raise ValueError(f"{name}: malformed result fields")
        elif (set(row) != {"id", "sqlstate", "message"} or not isinstance(row["message"], str)
              or not row["message"].strip()):
            raise ValueError(f"{name}: malformed failing outcome")
    return {row["id"]: row for row in rows}


def boundary_cases(base: dict) -> list[CaptureCase]:
    cases = []
    pairs = {pair["id"]: pair for pair in source()["pairs"]}
    for name, outcome in base.items():
        if not name.endswith("/distance") or name.split("/")[0] not in pairs or outcome["sqlstate"] != "00000":
            continue
        bits = outcome["row"]["distance_bits"]
        if bits is None:
            continue
        distance = struct.unpack(">d", bytes.fromhex(bits))[0]
        if not math.isfinite(distance):
            continue
        pair_id, order, mode, _ = name.split("/")
        pair = pairs[pair_id]
        a, b = geography(pair["left"]), geography(pair["right"])
        if order == "rl":
            a, b = b, a
        argument = {"default": "", "sphere": ",false", "spheroid": ",true"}[mode]
        for label, radius in (("below", math.nextafter(distance, -math.inf)), ("at", distance),
                              ("above", math.nextafter(distance, math.inf)), ("plus-1e-7", distance + 1e-7)):
            cases.append(within_case(name.removesuffix("distance") + label, a, b, literal(repr(radius)), argument))
    if not cases:
        raise ValueError("no finite captured distances for boundary SQL")
    pair = pairs["sphere-rounded"]
    for i, radius in enumerate(source()["sphere_transition_radii_m"]):
        cases.append(within_case(f"sphere-transition/{i}", geography(pair["left"]), geography(pair["right"]),
                                 literal(radius), ",false"))
    return cases


def input_bytes() -> bytes:
    return (json.dumps(source(), indent=1, ensure_ascii=False) + "\n").encode()


def normalized_point(wkt: str | None) -> str:
    if wkt is None:
        return "NULL"
    if "EMPTY" in wkt:
        return wkt
    prefix, ordinates = wkt.split("(")
    values = ordinates.rstrip(")").split()
    longitude, latitude = (math.remainder(float(v), 360) for v in values[:2])
    if latitude > 90:
        latitude = 180 - latitude
    elif latitude < -90:
        latitude = -180 - latitude
    return prefix + "(" + " ".join([repr(longitude), repr(latitude), *values[2:]]) + ")"


def sdk_rows(directory: Path = DIRECTORY) -> str:
    """Render normalized Point inputs and binary64 Distance answers from sealed data."""
    oracle_manifest.check(directory, json.loads((directory / "manifest.json").read_bytes()))
    base = outcomes(directory / "base.jsonl", base_cases())

    lines = ["# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
             "# SPDX-License-Identifier: Apache-2.0",
             "# Generated by tools/geography_point_fixture.py sdk; sealed Point Distance rows."]
    groups = (("", source()["pairs"], ("default", "sphere", "spheroid")),
              ("sweep/", source()["distance_sweep"], ("sphere", "spheroid")))
    for prefix, pairs, modes in groups:
        for pair in pairs:
            for order, a, b in (("lr", pair["left"], pair["right"]), ("rl", pair["right"], pair["left"])):
                for mode in modes:
                    name = f"{prefix}{pair['id']}/{order}/{mode}/distance"
                    row = base[name]
                    if row["sqlstate"] != "00000":
                        raise ValueError(f"{name}: unexpected Distance error")
                    bits = row["row"]["distance_bits"]
                    expected = "NULL" if bits is None else struct.unpack(">d", bytes.fromhex(bits))[0].hex()
                    lines.append("\t".join((name, mode, normalized_point(a), normalized_point(b), expected)))
    return "\n".join(lines) + "\n"


def sdk_within_rows(directory: Path = DIRECTORY) -> str:
    """Render captured strict/radius guards, separate from mathematical boundary answers."""
    oracle_manifest.check(directory, json.loads((directory / "manifest.json").read_bytes()))
    base = outcomes(directory / "base.jsonl", base_cases())
    pairs = {pair["id"]: pair for pair in source()["pairs"]}
    lines = ["# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
             "# SPDX-License-Identifier: Apache-2.0",
             "# Generated by tools/geography_point_fixture.py sdk-within; native Point DWithin guards."]
    for name, outcome in base.items():
        if not name.startswith("radius/"):
            continue
        _, pair, mode, _ = name.split("/")
        row = outcome["row"]
        bits = row["radius_bits"]
        radius = "0x0p+0" if bits is None else struct.unpack(">d", bytes.fromhex(bits))[0].hex()
        answer = "NULL" if row["within"] is None else str(int(row["within"]))
        for order, a, b in [("lr", pairs[pair]["left"], pairs[pair]["right"]),
                            ("rl", pairs[pair]["right"], pairs[pair]["left"])]:
            lines.append("\t".join((name + "/" + order, mode, normalized_point(a),
                                    normalized_point(b), radius, str(int(bits is not None)), answer)))
    if len(lines) == 3:
        raise ValueError("no captured Point DWithin guard rows")
    return "\n".join(lines) + "\n"


def metadata() -> dict:
    return {
        "authorship": "cuGeo-authored",
        "comparison": {
            "distance_absolute_m": {"sphere": 1e-6, "spheroid": 1e-6},
            "null_empty_sqlstate": "exact",
            "within": "exact captured Boolean; no distance tolerance",
        },
        "generator": "tools/geography_point_fixture.py",
        "package_origin": "https://apt.postgresql.org/pub/repos/apt/pool/main/",
    }


def check(directory: Path = DIRECTORY) -> tuple[int, int]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if not isinstance(manifest.get("reference"), dict) or manifest["reference"].get("kind") != "native":
        raise ValueError("Point oracle requires a native reference identity")
    queries = base_cases()
    base = outcomes(directory / "base.jsonl", queries)
    boundaries = boundary_cases(base)
    boundary = outcomes(directory / "boundary.jsonl", boundaries)
    rendered = {"inputs.json": input_bytes(), "capture.sql": render(queries).encode(),
                "boundary.sql": render(boundaries).encode()}
    oracle_manifest.check(directory, manifest, rendered=rendered, fields=metadata())
    if SDK_FIXTURE.read_text() != sdk_rows(directory):
        raise oracle_manifest.StoredOracleError("rendered files: point_geography.tsv is stale")
    if SDK_WITHIN_FIXTURE.read_text() != sdk_within_rows(directory):
        raise oracle_manifest.StoredOracleError("rendered files: point_geography_within.tsv is stale")
    return len(base), len(boundary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inputs", "capture", "boundaries", "sdk", "sdk-within", "check"))
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    if args.command == "inputs":
        print(input_bytes().decode(), end="")
    elif args.command == "capture":
        print(render(base_cases()), end="")
    elif args.command == "sdk":
        print(sdk_rows(args.directory), end="")
    elif args.command == "sdk-within":
        print(sdk_within_rows(args.directory), end="")
    elif args.command == "boundaries":
        print(render(boundary_cases(outcomes(args.directory / "base.jsonl", base_cases()))), end="")
    else:
        print("PASS geography-point: %d base, %d boundary outcomes" % check(args.directory))


if __name__ == "__main__":
    main()
