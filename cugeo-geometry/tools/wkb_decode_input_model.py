#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Emit bounded geometry-source inputs for the WKB decode and row-error live tests.

Parquet Point values come from retained srid-label SQL oracle captures. Polygon,
dimensional and malformed bytes are WKB input models. Source-rejection inputs
reuse sealed format files and the source owners' bounded corruption models;
their expected rows/codes remain the retained SQL/GDAL captures and source
contracts. The emitter runs no SQL and produces no reference answers.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import tempfile
import json
from pathlib import Path
import struct

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/execution/tests/fixtures/limit-zero-output"


def polygon(dimensions: int = 2, measured: bool = False) -> bytes:
    kind = 2003 if measured else 1003 if dimensions == 3 else 3
    points = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 0.0)]
    return struct.pack("<BIII", 1, kind, 1, len(points)) + b"".join(
        struct.pack("<" + "d" * dimensions, *xy, *([7.0] if dimensions == 3 else []))
        for xy in points
    )


def emit(output: Path) -> None:
    fixture = json.loads((ROOT / "tests/fixtures/srid-label/manifest.json").read_text())
    answers = {case["name"]: case["answer"] for case in fixture["cases"] if "answer" in case}
    value = lambda name: bytes.fromhex(answers[name]["ewkb"])
    point = value("plain_one_argument")
    encoded = value("encoded_one_argument")
    empty = value("set_empty_zero")
    models = {}

    def table(name: str, rows: list[tuple[int, bytes | None, str]], declared=None) -> None:
        payloads = [None if i % 3 == 0 else b"\x00\xff" if i % 3 == 1 else b"" for i, _, _ in rows]
        schema = pa.schema([pa.field("id", pa.int64(), nullable=False),
                            pa.field("g", pa.binary()), pa.field("payload", pa.binary())])
        if declared is not None:
            geo = {"version": "1.1.0", "primary_column": "g", "columns": {"g": {
                "encoding": "WKB", "geometry_types": declared, "crs": None}}}
            schema = schema.with_metadata({b"geo": json.dumps(geo).encode()})
        data = pa.Table.from_arrays([pa.array([r[0] for r in rows], type=pa.int64()),
                                    pa.array([r[1] for r in rows], type=pa.binary()),
                                    pa.array(payloads, type=pa.binary())], schema=schema)
        pq.write_table(data, output / f"{name}.parquet", row_group_size=2)
        models[name] = [{"id": i, "raw": raw.hex() if raw is not None else None,
                         "kind": kind, "payload": payload.hex() if payload is not None else None}
                        for (i, raw, kind), payload in zip(rows, payloads)]

    table("mixed", [(0, point, "point"), (1, encoded, "point"),
        (2, value("encoded_override_3857"), "point"), (3, None, "null"),
        (4, empty, "empty"), (5, value("set_empty_epsg_4326"), "empty"),
        (6, encoded, "point")])
    table("plain", [(0, point, "point"), (1, None, "null"),
                     (2, empty, "empty"), (3, point, "point")])
    table("nulls", [(0, None, "null"), (1, None, "null")])
    table("empty", [])
    poly = polygon()
    poly_empty = struct.pack("<BII", 1, 3, 0)
    rows = [(0, poly, "polygon"), (1, None, "null"), (2, poly_empty, "polygon_empty"),
            (3, poly, "polygon"), (4, poly, "polygon"), (5, point, "point"),
            (6, None, "null"), (7, b"\x01\x02", "malformed"),
            (8, polygon(3), "polygon_z"), (9, polygon(3, True), "polygon_m")]
    table("declared", rows, ["Polygon"])
    table("unrestricted", rows)
    table("multifamily", rows, ["Point", "Polygon"])
    multi_point = struct.pack("<BII", 1, 4, 2) + point * 2
    line = struct.pack("<BII4d", 1, 2, 2, 1.0, 2.0, 3.0, 4.0)
    multi_line = struct.pack("<BII", 1, 5, 1) + line
    decode_only = [(0, multi_point, "multi_point"), (1, multi_line, "multi_line"),
                   (2, None, "null"), (3, struct.pack("<BII", 1, 4, 0), "multi_empty")]
    table("decode_only", decode_only)
    table("decode_only_declared", decode_only, ["Polygon"])
    (output / "models.json").write_text(json.dumps(models, indent=2) + "\n")


# Independent source models: malformed row 2, NULL row 3, EMPTY row 4,
# and duplicate valid coordinates with distinct occurrence identities.
TYPED_ROWS = [(1, ("point", 0.5, 0.5)), (2, "TRUNCATED_POINT"), (3, None),
              (4, "EMPTY_POINT"), (5, ("point", 2.5, 0.5)), (6, ("point", 0.5, 0.5))]
DAMAGED_SOURCE = [(1, ("point", 0.5, 0.5)), (2, "MALFORMED"), (3, None), (4, ("point", 5.0, 5.0))]
SOURCES = {"shp": ("damaged_shp.shp",), "fgb": ("damaged_fgb.fgb",)}


def _typed_values():
    return [None if shape is None else {"type": "Point", "coordinates":
            [1] if shape == "TRUNCATED_POINT" else [] if shape == "EMPTY_POINT" else list(shape[1:])}
            for _, shape in TYPED_ROWS]


def _wkb(shape):
    if shape is None:
        return None
    if shape in ("TRUNCATED_POINT", "MALFORMED"):
        return struct.pack("<BId", 1, 1, 0.5)
    if shape == "EMPTY_POINT":
        return struct.pack("<BIdd", 1, 1, math.nan, math.nan)
    return struct.pack("<BIdd", 1, 1, *shape[1:])


def _quoted(name):
    return '"' + name.replace('"', '""') + '"'

def reader_inputs(directory):
    """Build bounded source corruptions beside frozen independent row captures."""
    import filegdb_file_fixture as fgdb
    import kml_file_fixture as kml
    sys.path.insert(0, str(ROOT / "backends/cudf/tests"))
    from geopackage.geometry_rejections import inputs as gpkg_inputs

    def checked(path, digest):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{path}: independent input hash differs")
        return raw

    def entry(name, path, format, layer, columns, rows, rejected, select, fatal=None, options=None, srid=4326):
        return {"name": name, "source": {"path": path.relative_to(directory).as_posix(),
                "format": format, "options": options if options is not None else {"layer": layer}},
                "columns": columns, "rows": rows, "rejected": rejected, "select": select,
                "fatal": fatal, "srid": srid}

    specs = []
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    for name in ("damaged_shp.shp", "damaged_shp.shx", "damaged_shp.dbf", "damaged_fgb.fgb"):
        (directory / name).write_bytes(checked(FIXTURE / name, manifest["sha256"][name]))
    for kind, format in (("shp", "shapefile"), ("fgb", "flatgeobuf")):
        file = SOURCES[kind][0]
        path = directory / file
        specs.append(entry(kind, path, format, None, [("d_id", "bigint")],
            [[key, _wkb(shape).hex() if shape is not None else None] for key, shape in DAMAGED_SOURCE],
            {2: 7}, "CAST(d_id AS bigint) AS d_id, ST_GeomFromWKB(geometry) AS geometry", options={}, srid=0))
    for kind in ("hex", "xy"):
        path = directory / f"{kind}.csv"
        rows = TYPED_ROWS
        rejected = {2: 7}
        if kind == "hex":
            path.write_text("d_id,raw\n" + "".join(f"{key},{_wkb(shape).hex() if shape is not None else ''}\n"
                for key, shape in TYPED_ROWS))
            geometry = {"type": "hex_wkb", "column": "raw"}
        else:
            rows = [(key, "TRUNCATED_POINT" if key == 4 else shape) for key, shape in TYPED_ROWS]
            rejected[4] = 7
            values = {1: "0.5,0.5", 2: "bad,2", 3: ",", 4: "NaN,NaN", 5: "2.5,0.5", 6: "0.5,0.5"}
            path.write_text("d_id,x,y\n" + "".join(f"{key},{values[key]}\n" for key, _ in TYPED_ROWS))
            geometry = {"type": "point_xy", "x": "x", "y": "y"}
        specs.append(entry(f"csv-{kind}", path, "csv", None, [("d_id", "bigint")],
            [[key, _wkb(shape).hex() if shape is not None else None] for key, shape in rows],
            rejected, "d_id, geometry", options={"geometry": geometry, "srid": 4326}))

    path = directory / "typed.geojsonseq"
    path.write_text("".join(json.dumps({"type": "Feature", "geometry": geometry, "properties": {"d_id": key}},
        ensure_ascii=False) + "\n" for (key, _), geometry in zip(TYPED_ROWS, _typed_values(), strict=True)))
    specs.append(entry("geojson-sequence", path, "geojsonseq", None, [("d_id", "bigint")],
        [[key, _wkb(shape).hex() if shape is not None else None] for key, shape in TYPED_ROWS],
        {2: 7}, "d_id, geometry", options={}))

    for case in kml.rejection_inputs():
        if case["fatal"] is not None:
            continue
        path = directory / ("kml-" + case["name"] + ".kml")
        path.write_text(case["xml"])
        specs.append(entry("kml-" + case["name"], path, "kml", "Demand",
            [("d_id", "bigint"), ("id", "text"), ("Name", "text"), ("description", "text"), ("label", "text")],
            [[row["ordinal"], row["id"], row["Name"], None, row["label"], row["geometry"]] for row in case["rows"]],
            {row["ordinal"]: row["status"] for row in case["rows"] if row["status"]},
            'CAST(ordinal AS bigint) AS d_id, id, "Name", description, label, geometry'))

    frozen = ROOT / "tests/fixtures/filegdb"
    variants = list(fgdb.rejected_geometry_inputs(frozen, directory))
    # The source owner validates the complete frozen FileGDB inventory before mutation.
    from filegdb_oracle import checked_manifest
    manifest, _ = checked_manifest(frozen)
    ordinary = next(item for item in manifest["databases"] if item["name"] == "ordinary")
    layers = json.loads((frozen / ordinary["decoded"]).read_text())
    points = next(layer for layer in layers if layer["name"] == "Points")["rows"]
    for name, path, rejected, fatal in variants:
        specs.append(entry("filegdb-" + name, path, "filegdb", "Points",
            [("d_id", "bigint"), ("label", "text"), ("value", "integer")],
            [[row["fid"], row["attributes"]["label"], row["attributes"]["value"], row["wkb"]] for row in points],
            {key: 23 for key in rejected}, '"OBJECTID" AS d_id, label, value, "SHAPE" AS geometry', fatal))

    frozen = ROOT / "tests/fixtures/osm_pbf"
    manifest = json.loads((frozen / "manifest.json").read_text())
    for case in manifest["cases"]:
        if case["group"] != "invalid-geometry":
            continue
        name = case["name"]
        path = directory / (name + ".osm.pbf")
        path.write_bytes(checked(frozen / path.name, case["sha256"]))
        layer = json.loads(checked(frozen / case["rows"], case["rows_sha256"]))["multipolygons"]
        names = list(layer["schema"])
        rows = [[row["osm_id"] or row["osm_way_id"], *(row[name] for name in names), row["geometry"]]
                for row in layer["rows"]]
        specs.append(entry("osm-" + name, path, "osm_pbf", "multipolygons",
            [("d_id", "text"), *((name, "text") for name in names)], rows,
            {int(row["osm_id"] or row["osm_way_id"]): 7 for row in layer["rows"] if "geometry_sqlstate" in row},
            "COALESCE(osm_id,osm_way_id) AS d_id, " + ", ".join(map(_quoted, names)) + ", geometry"))

    frozen = ROOT / "tests/fixtures/geopackage"
    manifest = json.loads((frozen / "manifest.json").read_text())
    capture = manifest["files"]["epsg.gpkg"]
    checked(frozen / "epsg.gpkg", manifest["sha256"]["epsg.gpkg"])
    def signed_rows(_):
        rows = [list(row) for row in capture["rows"] if int(row[0]) in (1, 4, 7, 10, 13, 19, 37)]
        for row in rows:
            row[0] = str(-int(row[0])); row[1] = "i" + row[0]
        return (sorted(rows, key=lambda row: int(row[0])),)
    for name, path, captured, rejected, fatal in gpkg_inputs(directory, frozen / "epsg.gpkg", signed_rows):
        def value(raw):
            if raw == "-": return None
            if raw[0] == "i": return int(raw[1:])
            if raw[0] == "r": return struct.unpack("<d", bytes.fromhex(raw[1:]))[0]
            if raw[0] == "t": return bytes.fromhex(raw[1:]).decode()
            if raw[0] == "b": return {"bytes": raw[1:]}
            raise ValueError(raw[0])
        rows = [[int(row[0]), *(value(raw) for raw in row[3:]), row[2][1:] if row[2] != "-" else None]
                for row in captured[0]]
        specs.append(entry("gpkg-" + path.stem, path, "geopackage", "features",
            [("d_id", "bigint"), ("integer", "bigint"), ("real", "double precision"), ("text", "text"), ("blob", "bytea")],
            rows, {key: 23 for key in rejected}, 'fid AS d_id, "integer", "real", "text", blob, shape AS geometry', fatal))
    for spec in specs:
        path = directory / spec["source"]["path"]
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        if spec["source"]["format"] == "shapefile":
            files = [path.with_suffix("." + suffix) for suffix in ("shp", "shx", "dbf")]
        if spec["source"]["format"] == "geopackage":
            # SQLite versions can write different page bytes for the same bounded mutation.
            spec["derived_from"] = {"tests/fixtures/geopackage/epsg.gpkg": manifest["sha256"]["epsg.gpkg"]}
        else:
            spec["sha256"] = {file.relative_to(directory).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                              for file in files if file.is_file()}
        spec["rejected"] = {str(key): code for key, code in spec["rejected"].items()}
    return specs

def _reader_queries(spec):
    attrs = ", ".join(_quoted(name) for name, _ in spec["columns"])
    keys = sorted(spec["rejected"], key=int)
    def identity(key):
        return "'" + key.replace("'", "''") + "'" if dict(spec["columns"])["d_id"] == "text" else key
    point = f"ST_SetSRID(ST_MakePoint(9,9),{spec['srid']})"
    guard = "d_id NOT IN (" + ",".join(map(identity, keys)) + ")"
    cases = {"attributes": f"SELECT {attrs} FROM t ORDER BY d_id", "count": "SELECT COUNT(*) AS n FROM t"}
    if spec["fatal"] is not None:
        return cases, {"source-required": ("SELECT geometry FROM t", spec["fatal"])}
    cases.update({
        "filtered": f"SELECT {attrs}, geometry FROM t WHERE {guard} ORDER BY d_id",
        "derived": f"SELECT {attrs}, geometry FROM (SELECT * FROM t) s WHERE {guard} ORDER BY d_id",
        "case": f"SELECT {attrs}, CASE WHEN {guard} THEN geometry ELSE NULL::geometry END AS geometry FROM t ORDER BY d_id",
        "coalesce": f"SELECT {attrs}, COALESCE(CASE WHEN {guard} THEN geometry END, {point}) AS geometry FROM t ORDER BY d_id",
        "limit": f"SELECT {attrs}, geometry FROM t ORDER BY CASE WHEN {guard} THEN 0 ELSE 1 END, d_id LIMIT 1",
        "filter-null": f"SELECT {attrs}, geometry FROM t WHERE NULL::boolean AND ST_NPoints(geometry) >= 0",
        "two-errors": f"SELECT {attrs}, geometry FROM t WHERE ST_NPoints(geometry) >= 0 AND 1/(CASE WHEN d_id={identity(keys[0])} THEN 0 ELSE 1 END) >= -999 AND {guard} ORDER BY d_id",
        "equi-operand": f"SELECT d.* FROM t d JOIN (SELECT d_id AS k FROM t WHERE {guard}) a ON d.d_id=a.k ORDER BY d.d_id",
        "group-filtered": f"SELECT ST_NPoints(geometry) AS points, COUNT(*) AS n FROM t WHERE {guard} GROUP BY ST_NPoints(geometry) ORDER BY points",
        "membership-filtered": f"SELECT {attrs}, geometry FROM t WHERE {guard} AND (ST_NPoints(geometry) IN (0,1) OR ST_NPoints(geometry) > 1) ORDER BY d_id",
    })
    errors = {}
    for key in keys:
        for name, sql in {
            "output": "SELECT geometry FROM t",
            "is-null": "SELECT geometry IS NULL AS n FROM t",
            "value-null": "SELECT NULL::boolean AND ST_NPoints(geometry) >= 0 AS b FROM t",
            "group": "SELECT ST_NPoints(geometry) AS points, COUNT(*) AS n FROM t",
            "membership": "SELECT d_id FROM t",
            "sort": "SELECT d_id FROM t",
        }.items():
            suffix = {"group": " GROUP BY ST_NPoints(geometry)", "membership": " AND ST_NPoints(geometry) IN (0,1)",
                      "sort": " ORDER BY ST_NPoints(geometry) LIMIT 1"}.get(name, "")
            domain = f"({guard} OR d_id={identity(key)})" if name == "sort" else f"d_id={identity(key)}"
            errors[f"{name}-{key}"] = (f"{sql} WHERE {domain}{suffix}", spec["rejected"][str(key)])
    return cases, errors

def check_reader_results(observations):
    """Compare complete public rows; only format-computed coordinates admit tolerance."""
    sys.path.insert(0, str(ROOT / "backends/cudf/tests"))
    from filegdb_schema_oracle import geometry_matches as grid_geometry_matches
    from kml_source_oracle import geometry_matches as computed_geometry_matches
    from geometry_makevalid_oracle import decode
    def ordinate_bits(tree):
        if isinstance(tree, list): return [ordinate_bits(value) for value in tree]
        if isinstance(tree, str) and math.isnan(struct.unpack(">d", bytes.fromhex(tree))[0]): return "NaN"
        return tree
    specs = {spec["name"]: spec for spec in json.loads((FIXTURE / "typed.json").read_text())["readers"]}
    if not observations: raise SystemExit("empty reader comparison")
    for observation in observations:
        spec = specs[observation["source"]]
        case = next(case for case in spec["cases"] if case["name"] == observation["case"])
        actual, expected = observation["actual"].splitlines(), case["expected"].splitlines()
        label = observation["label"]
        if len(actual) != len(expected) or actual[0] != expected[0]:
            raise SystemExit(f"{label}: complete row count or header differs")
        for row, (got, want) in enumerate(zip(actual[1:], expected[1:], strict=True)):
            got, want = got.split("\t"), want.split("\t")
            if len(got) != len(case["types"]) or len(want) != len(got):
                raise SystemExit(f"{label}: row {row} width differs")
            for column, (a, b, kind) in enumerate(zip(got, want, case["types"], strict=True)):
                equal = a == b
                if kind == "double precision" and a != "\\N" and b != "\\N":
                    equal = struct.pack("<d", float(a)) == struct.pack("<d", float(b))
                if kind == "geometry" and a != "\\N" and b != "\\N":
                    if spec["source"]["format"] == "filegdb":
                        equal = grid_geometry_matches(a, b, (-1000, -1000, -1000, -1000))
                    elif spec["source"]["format"] in ("kml", "osm_pbf"):
                        equal = computed_geometry_matches(a, b, 1e-12)
                    else:
                        equal = ordinate_bits(decode(a)) == ordinate_bits(decode(b))
                if not equal:
                    raise SystemExit(f"{label}: row {row} column {column} ({kind}) differs")
    print(f"reader demand: {len(observations)} complete public results checked")

def check_fixtures():
    """Check independent reader models/SQL and nonnullable inputs against sealed captures."""
    typed = json.loads((FIXTURE / "typed.json").read_text())
    with tempfile.TemporaryDirectory() as scratch:
        specs = reader_inputs(Path(scratch))
        recorded = typed["readers"]
        if [spec["name"] for spec in specs] != [spec["name"] for spec in recorded]:
            raise ValueError("reader demand inventory differs")
        for spec, saved in zip(specs, recorded, strict=True):
            if {key: value for key, value in saved.items() if key not in ("cases", "errors")} != json.loads(json.dumps(spec)):
                raise ValueError(f"{spec['name']}: reader inputs differ")
            cases, errors = _reader_queries(spec)
            codes = {7: "CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH", 23: "CUGEO_GEOMETRY_CUDF_IO_ERROR", 25: "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"}
            if ({case["name"]: case["sql"] for case in saved["cases"]} != cases or
                    {case["name"]: (case["sql"], case["code"]) for case in saved["errors"]} !=
                    {name: (sql, codes[code]) for name, (sql, code) in errors.items()}):
                raise ValueError(f"{spec['name']}: reader query inventory differs")
    import wkb_emptiness_file_fixture as wkb
    import oracle_manifest
    root = ROOT / "crates/execution/tests/fixtures/wkb-decode-domain"
    values = [(1, wkb.point((1.0, 2.0))), (2, b"\x01\x02"), (3, wkb.point((3.0, -4.0))),
              (5, wkb.point((5.0, 6.0))), (6, wkb.point((math.nan, math.nan))), (7, wkb.point((1.0, 2.0)))]
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("geom", pa.binary(), nullable=False)])
    expected = pa.Table.from_pylist([dict(zip(("id", "geom"), row)) for row in values], schema=schema)
    oracle_manifest.check_table("nonnullable.parquet", pq.read_table(root / "nonnullable.parquet"), expected)
    manifest = json.loads((root / "manifest.json").read_text())
    prefix = "ST_GeomFromWKB(geom)"
    successes = {
        "filtered": f"SELECT id, {prefix} FROM nonnullable WHERE id <> 2",
        "derived-filtered": f"SELECT id, g FROM (SELECT id, {prefix} AS g FROM nonnullable) s WHERE id <> 2",
        "case": f"SELECT id, CASE WHEN id = 2 THEN ST_GeomFromText('POINT(9 9)') ELSE {prefix} END FROM nonnullable",
        "coalesce": f"SELECT id, COALESCE(CASE WHEN id = 2 THEN 0.0 ELSE ST_X({prefix}) END, -1.0) FROM nonnullable",
        "filter-null": f"SELECT id, ST_X({prefix}) FROM nonnullable WHERE NULL::boolean AND ST_X({prefix}) > 0",
        "two-errors": f"SELECT id, {prefix} FROM nonnullable WHERE ST_X({prefix}) > 0 AND 1 / (id - 2) > 0 AND id <> 2",
        "equi-operand": f"SELECT id, {prefix} FROM nonnullable JOIN keys ON id = k",
        "sort-limit": f"SELECT id, {prefix} FROM nonnullable ORDER BY id LIMIT 1"}
    failures = {
        "demanded": f"SELECT id, {prefix} FROM nonnullable WHERE id = 2",
        "null-test": f"SELECT id FROM nonnullable WHERE id = 2 AND {prefix} IS NULL",
        "value-null": f"SELECT id, NULL::boolean AND ST_X({prefix}) > 0 FROM nonnullable WHERE id = 2",
        "count": f"SELECT count({prefix}) FROM nonnullable WHERE id = 2"}
    for group, corpus in (("cases", successes), ("errors", failures)):
        saved = [case for case in manifest[group] if case["name"].startswith("nonnullable-")]
        if [case["name"] for case in saved] != ["nonnullable-" + name for name in corpus]:
            raise ValueError(f"nonnullable {group} inventory differs")
        for case in saved:
            sql = corpus[case["name"].removeprefix("nonnullable-")]
            if (root / (case["name"] + ".sql")).read_text() != sql + "\n":
                raise ValueError(f"{case['name']}: SQL differs")
            words = sql.replace(",", " ").split()
            reads = [table for table in ("nonnullable", "keys") for word in words if word == table]
            if case["chunked"] != (bool(reads) and len(reads) == len(set(reads))):
                raise ValueError(f"{case['name']}: declared delivery differs")
            if group == "cases":
                name = case["name"].removeprefix("nonnullable-")
                kinds = "if" if name in ("coalesce", "filter-null") else "it"
                if (case["types"], case["ordered"], case["empty"]) != (kinds, name == "sort-limit", name == "filter-null"):
                    raise ValueError(f"{case['name']}: result contract differs")
                rows = (root / (case["name"] + ".tsv")).read_text().splitlines()
                if (bool(rows) == case["empty"] or any(len(row.split("\t")) != len(kinds) for row in rows)):
                    raise ValueError(f"{case['name']}: empty/row-width contract differs")
            if group == "errors" and (case["code"], case["sqlstate"]) != ("CUGEO_GEOMETRY_CUDF_INVALID_WKB", "XX000"):
                raise ValueError(f"{case['name']}: error taxonomy differs")
    print(f"reader models: {len(specs)}; nonnullable: {len(successes)} results/{len(failures)} errors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--corpus", choices=("wkb", "source-rejections"), default="wkb")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_fixtures()
    elif args.observations:
        check_reader_results(json.loads(args.observations.read_text()))
    elif args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.corpus == "wkb":
            emit(args.output)
        else:
            print(json.dumps(reader_inputs(args.output), ensure_ascii=False, allow_nan=False))
    else:
        parser.error("--output, --observations or --check is required")
