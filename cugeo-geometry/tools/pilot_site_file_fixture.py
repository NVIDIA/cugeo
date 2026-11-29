#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check retained typed site-suitability SQL workflow captures, offline.

Owns tests/fixtures/pilot-workflows/site answers/manifest; SQL inputs are
hashed. Independently captured complete/staged answers are unordered bags
of Int64 IDs, Int32 payloads and WKB in planar SRID 0 XY coordinate units.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases  # noqa: E402
import geometry_buffer_oracle as geometry  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import staged_sql  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import oracle_manifest  # noqa: E402
from spatialbench_q10_file_fixture import _decode_point  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/site"
SHARED_INPUTS = tuple(f"{inputs.TINY.relative_to(ROOT).as_posix()}/{name}" for name in
                      ("inputs.json", "parcels.parquet", "exclusion_zones.parquet", "transit.parquet"))
DEFAULT_INSET = inputs.PARAMETERS["study_area_inset_fraction"]
CASES = (("default_empty", DEFAULT_INSET, True), ("nonempty", 0.02, False))
STAGES = ("bounds", "study", "clipped", "exclusion_inputs", "exclusion_union",
          "suitable", "station_buffers", "final")
CONTROLS = ("wrong_difference", "wrong_join")
ANSWERS = (*STAGES, "complete", *CONTROLS)
FIELDS = {
    "bounds": (("parcel_count", pa.int64()),),
    "study": (("parcel_count", pa.int64()),),
    "clipped": (("parcel_id", pa.int64()),),
    "exclusion_inputs": (("exclusion_id", pa.int64()), ("exclusion_type", pa.int32())),
    "exclusion_union": (("exclusion_count", pa.int64()),),
    "suitable": (("parcel_id", pa.int64()),),
    "station_buffers": (("station_id", pa.int64()),),
    "final": (("parcel_id", pa.int64()),),
}
for _answer in ("complete", *CONTROLS):
    FIELDS[_answer] = FIELDS["final"]
PG_TYPES = {stage: tuple("integer" if kind == pa.int32() else "bigint"
                         for _, kind in fields) + ("geometry",)
            for stage, fields in FIELDS.items()}
SQL_OPERATOR_TEXT = {
    'complete.sql': (
        'WITH parameters AS ( SELECT 0.2::double precision AS inset_fraction, 200.0::double '
        'precision AS station_radius ), bounds AS ( SELECT count(*)::bigint AS parcel_count, '
        'ST_Envelope(ST_Collect(ST_GeomFromWKB(geometry, 0))) AS geom FROM parcels WHERE geometry '
        'IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(geometry, 0)) ), study AS ( SELECT '
        'b.parcel_count, ST_MakeEnvelope( ST_XMin(b.geom) + (ST_XMax(b.geom) - ST_XMin(b.geom)) * '
        'p.inset_fraction, ST_YMin(b.geom) + (ST_YMax(b.geom) - ST_YMin(b.geom)) * '
        'p.inset_fraction, ST_XMax(b.geom) - (ST_XMax(b.geom) - ST_XMin(b.geom)) * '
        'p.inset_fraction, ST_YMax(b.geom) - (ST_YMax(b.geom) - ST_YMin(b.geom)) * '
        'p.inset_fraction, 0) AS geom FROM bounds b CROSS JOIN parameters p ), clipped AS ( SELECT '
        'parcel_id, ST_CollectionExtract( ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom), '
        '3) AS geom FROM parcels p CROSS JOIN study s WHERE p.geometry IS NOT NULL AND '
        'ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom) ), exclusion_inputs AS ( SELECT '
        'exclusion_id, exclusion_type, ST_GeomFromWKB(geometry, 0) AS geom FROM exclusion_zones '
        'WHERE geometry IS NOT NULL ), exclusion_union AS ( SELECT count(*)::bigint AS '
        'exclusion_count, ST_Union(geom) AS geom FROM exclusion_inputs ), suitable AS ( SELECT '
        'c.parcel_id, ST_Difference(c.geom, e.geom) AS geom FROM clipped c CROSS JOIN '
        'exclusion_union e ), station_buffers AS ( SELECT t.station_id, '
        "ST_Buffer(ST_GeomFromWKB(t.geometry, 0), p.station_radius, 'quad_segs=8') AS geom FROM "
        'transit t CROSS JOIN parameters p WHERE t.geometry IS NOT NULL ) SELECT s.parcel_id, '
        's.geom FROM suitable s WHERE NOT ST_IsEmpty(s.geom) AND EXISTS ( SELECT 1 FROM '
        'station_buffers t WHERE ST_Intersects(s.geom, t.geom) )'
    ),
    'staged.sql': (
        'CREATE TEMP VIEW site_bounds AS SELECT count(*)::bigint AS parcel_count, '
        'ST_Envelope(ST_Collect(ST_GeomFromWKB(geometry, 0))) AS geom FROM parcels WHERE geometry '
        'IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(geometry, 0)); CREATE TEMP VIEW site_study '
        'AS SELECT b.parcel_count, ST_MakeEnvelope( ST_XMin(b.geom) + (ST_XMax(b.geom) - '
        'ST_XMin(b.geom)) * 0.2, ST_YMin(b.geom) + (ST_YMax(b.geom) - ST_YMin(b.geom)) * 0.2, '
        'ST_XMax(b.geom) - (ST_XMax(b.geom) - ST_XMin(b.geom)) * 0.2, ST_YMax(b.geom) - '
        '(ST_YMax(b.geom) - ST_YMin(b.geom)) * 0.2, 0) AS geom FROM site_bounds b; CREATE TEMP VIEW '
        'site_clipped AS SELECT p.parcel_id, ST_CollectionExtract( '
        'ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom), 3) AS geom FROM parcels p CROSS '
        'JOIN site_study s WHERE p.geometry IS NOT NULL AND '
        'ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom); CREATE TEMP VIEW '
        'site_exclusion_inputs AS SELECT exclusion_id, exclusion_type, ST_GeomFromWKB(geometry, 0) '
        'AS geom FROM exclusion_zones WHERE geometry IS NOT NULL; CREATE TEMP VIEW '
        'site_exclusion_union AS SELECT count(*)::bigint AS exclusion_count, ST_Union(geom) AS geom '
        'FROM site_exclusion_inputs; CREATE TEMP VIEW site_suitable AS SELECT c.parcel_id, '
        'ST_Difference(c.geom, e.geom) AS geom FROM site_clipped c CROSS JOIN site_exclusion_union '
        'e; CREATE TEMP VIEW site_station_buffers AS SELECT station_id, '
        "ST_Buffer(ST_GeomFromWKB(geometry, 0), 200.0, 'quad_segs=8') AS geom FROM transit WHERE "
        'geometry IS NOT NULL; CREATE TEMP VIEW site_final AS SELECT s.parcel_id, s.geom FROM '
        'site_suitable s WHERE NOT ST_IsEmpty(s.geom) AND EXISTS ( SELECT 1 FROM '
        'site_station_buffers t WHERE ST_Intersects(s.geom, t.geom) );'
    ),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def schema(stage: str) -> pa.Schema:
    geo = json.loads(inputs.schema("parcels").metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = ["Polygon", "MultiPolygon"]
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[stage]]
    fields.append(pa.field("geometry", pa.binary(), nullable=False))
    metadata = dict(inputs.schema("parcels").metadata)
    metadata[b"geo"] = json.dumps(geo, sort_keys=True, separators=(",", ":")).encode()
    return pa.schema(fields, metadata=metadata)


def sql_asset(name: str, inset: float, root: Path = FIXTURE) -> str:
    if name not in ("complete.sql", "staged.sql") or inset not in (DEFAULT_INSET, 0.02):
        raise ValueError("undeclared site SQL asset or inset")
    authored_sql = (root / name).read_text().strip()
    sql = authored_sql.rstrip(";")
    literal = re.compile(rf"(?<![\w.]){re.escape(str(DEFAULT_INSET))}(?![\w.])")
    if len(literal.findall(sql)) != (1 if name == "complete.sql" else 4):
        raise ValueError(f"{name}: inset parameter authority differs")
    radius = str(inputs.PARAMETERS["site_transit_radius"])
    segments = inputs.PARAMETERS["buffer_segments_per_quadrant"]
    if name == "complete.sql":
        if sql.count(f"{radius}::double precision") != 1 or sql.count(f"quad_segs={segments}") != 1:
            raise ValueError("complete.sql: transit parameter authority differs")
    elif sql.count(radius) != 1 or sql.count(f"quad_segs={segments}") != 1:
        raise ValueError("staged.sql: transit parameter authority differs")
    _check_sql_operator_graph(name, authored_sql)
    return literal.sub(str(inset), sql)


def _check_sql_operator_graph(name: str, sql: str) -> None:
    """Require the complete authored fixed site SQL text."""
    if re.sub(r"\s+", " ", sql) != SQL_OPERATOR_TEXT[name]:
        raise ValueError(f"{name}: fixed site SQL operator authority differs")


def stage_queries(inset: float) -> tuple[tuple[str, str], ...]:
    """Return the authored stage SELECTs in dependency order."""
    return staged_sql.stage_queries(sql_asset("staged.sql", inset), STAGES, prefix="site_")


def _sources() -> tuple[capture.Source, ...]:
    sources = []
    for name, columns in (
        ("parcels", (("parcel_id", "bigint"), ("geometry", "bytea"))),
        ("exclusion_zones", (("exclusion_id", "bigint"), ("exclusion_type", "integer"),
                             ("geometry", "bytea"))),
        ("transit", (("station_id", "bigint"), ("geometry", "bytea"))),
    ):
        sources.append(capture.Source(name, pq.read_table(inputs.TINY / f"{name}.parquet"), columns))
    return tuple(sources)


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def _bag(table: pa.Table) -> Counter:
    return Counter(tuple(row.values()) for row in table.to_pylist())


def _ids(table: pa.Table, key: str) -> list[int]:
    return sorted(table.column(key).to_pylist())


def _rings(value: bytes, *, rectilinear: bool = True) -> tuple:
    facts = geometry.areal_wkb(value.hex())
    if facts["family"] not in (3, 6) or facts["srid"] != 0 or facts["zm"] != 0 or facts["empty"]:
        raise ValueError("site geometry is not a nonempty planar Polygon/MultiPolygon")
    parts = facts["sequence"].split("|") if facts["family"] == 6 else [facts["sequence"]]
    polygons = []
    for part in parts:
        rings = []
        for sequence in part.split(";"):
            ring = tuple(tuple(float(axis) for axis in point.split()) for point in sequence.split(","))
            if (len(ring) < 4 or ring[0] != ring[-1] or
                    any(len(point) != 2 or not all(map(math.isfinite, point)) for point in ring) or
                    (rectilinear and any(a[0] != b[0] and a[1] != b[1]
                                         for a, b in zip(ring, ring[1:])))):
                raise ValueError("site geometry ring differs from planar source")
            rings.append(ring)
        polygons.append(tuple(rings))
    return tuple(polygons)


def _vertices(shape):
    return (point for polygon in shape for ring in polygon for point in ring[:-1])


def _inside_ring(ring, x: float, y: float) -> bool:
    inside = False
    for (ax, ay), (bx, by) in zip(ring, ring[1:]):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def _inside(shape, x: float, y: float) -> bool:
    return any(_inside_ring(polygon[0], x, y) and
               not any(_inside_ring(hole, x, y) for hole in polygon[1:])
               for polygon in shape)


def _rectangle(shape, box) -> bool:
    x0, y0, x1, y1 = box
    return (len(shape) == 1 and len(shape[0]) == 1 and len(shape[0][0]) == 5 and
            set(shape[0][0][:-1]) == {(x0, y0), (x0, y1), (x1, y0), (x1, y1)})


def _signature(value: bytes, xs: list[float], ys: list[float]) -> tuple[bool, ...]:
    shape = _rings(value)
    if any(x not in xs or y not in ys for x, y in _vertices(shape)):
        raise ValueError("site geometry vertex differs from source grid")
    return tuple(_inside(shape, x, y) for x, y in _cells(xs, ys))


def _cells(xs: list[float], ys: list[float]):
    return (((left + right) / 2, (bottom + top) / 2)
            for left, right in zip(xs, xs[1:]) for bottom, top in zip(ys, ys[1:]))


def _witness(value: bytes, expected, xs: list[float], ys: list[float]) -> None:
    if _signature(value, xs, ys) != tuple(expected(x, y) for x, y in _cells(xs, ys)):
        raise ValueError("site geometry differs from source-derived witness")


def _check_geometry(name: str, tables: dict[str, pa.Table]) -> None:
    inset = next(inset for case, inset, _ in CASES if case == name)
    parcel_rows = pq.read_table(inputs.TINY / "parcels.parquet").to_pylist()
    parcels = {row["parcel_id"]: _rings(row["geometry"]) for row in parcel_rows
               if row["geometry"] is not None and
               not geometry.areal_wkb(row["geometry"].hex())["empty"]}
    coordinates = list(point for shape in parcels.values() for point in _vertices(shape))
    x0, x1 = min(x for x, _ in coordinates), max(x for x, _ in coordinates)
    y0, y1 = min(y for _, y in coordinates), max(y for _, y in coordinates)
    study = (x0 + (x1 - x0) * inset, y0 + (y1 - y0) * inset,
             x1 - (x1 - x0) * inset, y1 - (y1 - y0) * inset)
    for stage, box in (("bounds", (x0, y0, x1, y1)), ("study", study)):
        rows = tables[stage].to_pylist()
        if len(rows) != 1 or not _rectangle(_rings(rows[0]["geometry"]), box):
            raise ValueError(f"{name}: {stage} geometry differs from source bounds")

    exclusions = {row["exclusion_id"]: _rings(row["geometry"]) for row in
                  pq.read_table(inputs.TINY / "exclusion_zones.parquet").to_pylist()}
    xs = sorted({x for x, _ in coordinates} |
                {x for shape in exclusions.values() for x, _ in _vertices(shape)} |
                {study[0], study[2]})
    ys = sorted({y for _, y in coordinates} |
                {y for shape in exclusions.values() for _, y in _vertices(shape)} |
                {study[1], study[3]})

    def clipped(parcel_id, x, y):
        return (study[0] < x < study[2] and study[1] < y < study[3] and
                _inside(parcels[parcel_id], x, y))

    def excluded(x, y):
        return any(_inside(shape, x, y) for shape in exclusions.values())

    for row in tables["clipped"].to_pylist():
        _witness(row["geometry"], lambda x, y, pid=row["parcel_id"]: clipped(pid, x, y), xs, ys)
    union = tables["exclusion_union"].to_pylist()
    if len(union) != 1:
        raise ValueError(f"{name}: exclusion union occurrence differs")
    _witness(union[0]["geometry"], excluded, xs, ys)
    for row in tables["suitable"].to_pylist():
        _witness(row["geometry"], lambda x, y, pid=row["parcel_id"]:
                 clipped(pid, x, y) and not excluded(x, y), xs, ys)

    stations = {row["station_id"]: _decode_point(row["geometry"]) for row in
                pq.read_table(inputs.TINY / "transit.parquet").to_pylist()}
    radius = inputs.PARAMETERS["site_transit_radius"]
    edges = 4 * inputs.PARAMETERS["buffer_segments_per_quadrant"]
    for row in tables["station_buffers"].to_pylist():
        shape = _rings(row["geometry"], rectilinear=False)
        if len(shape) != 1 or len(shape[0]) != 1 or len(shape[0][0]) != edges + 1:
            raise ValueError(f"{name}: station buffer ring differs")
        cx, cy = stations[row["station_id"]]
        expected = tuple((round(cx + radius * math.cos(2 * math.pi * k / edges), 8),
                          round(cy + radius * math.sin(2 * math.pi * k / edges), 8))
                         for k in range(edges))
        observed = tuple((round(x, 8), round(y, 8)) for x, y in shape[0][0][:-1])
        if not any(all(observed[(start + direction * k) % edges] == expected[k]
                       for k in range(edges))
                   for start in range(edges) for direction in (1, -1)):
            raise ValueError(f"{name}: station buffer center, radius or segments differ")

    suitable = {row["parcel_id"]: row["geometry"] for row in tables["suitable"].to_pylist()}
    for stage in ("final", "complete"):
        for row in tables[stage].to_pylist():
            _rings(row["geometry"])
            if row["geometry"] != suitable.get(row["parcel_id"]):
                raise ValueError(f"{name}: {stage} geometry differs from suitable")
    if _bag(tables["wrong_join"]) != Counter({row: 2 * count for row, count in
                                              _bag(tables["final"]).items()}):
        raise ValueError(f"{name}: wrong station join geometry differs")
    for pid in (1, 2, 3) if tables["clipped"].num_rows else ():
        expected = Counter(tuple(clipped(pid, x, y) and not _inside(zone, x, y)
                                 for x, y in _cells(xs, ys)) for zone in exclusions.values())
        observed = Counter(_signature(row["geometry"], xs, ys) for row in
                           tables["wrong_difference"].to_pylist() if row["parcel_id"] == pid)
        if observed != expected:
            raise ValueError(f"{name}: pairwise Difference geometry differs")


def _captures(inset: float, root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stored answer's name, setup SQL and view, in capture order: the stages, the
    complete statement and the wrong-difference and wrong-join controls."""
    staged = sql_asset("staged.sql", inset, root)
    difference = """CREATE TEMP VIEW site_wrong_difference AS
        SELECT c.parcel_id, ST_Difference(c.geom, e.geom) AS geom
        FROM site_clipped c CROSS JOIN site_exclusion_inputs e"""
    return [
        *((stage, staged, f"site_{stage}") for stage in STAGES),
        ("complete", f"CREATE TEMP VIEW site_complete AS {sql_asset('complete.sql', inset, root)}",
         "site_complete"),
        ("wrong_difference", staged + ";" + difference + ";" +
         "CREATE TEMP VIEW site_wrong_difference_final AS SELECT s.parcel_id, s.geom "
         "FROM site_wrong_difference s WHERE NOT ST_IsEmpty(s.geom) AND EXISTS "
         "(SELECT 1 FROM site_station_buffers t WHERE ST_Intersects(s.geom, t.geom))",
         "site_wrong_difference_final"),
        ("wrong_join", staged + ";" +
         "CREATE TEMP VIEW site_wrong_join AS SELECT s.parcel_id, s.geom "
         "FROM site_suitable s JOIN site_station_buffers t ON ST_Intersects(s.geom, t.geom) "
         "WHERE NOT ST_IsEmpty(s.geom)", "site_wrong_join"),
    ]


FACT_SQL = ("SELECT ST_Equals(s.geom, ST_Difference(c.geom, e.geom)) "
            "FROM site_suitable s JOIN site_clipped c USING (parcel_id) "
            "JOIN site_exclusion_inputs e ON e.exclusion_id = 1 "
            "WHERE s.parcel_id = 1")


def capture_sql(root: Path = FIXTURE) -> str:
    """The capture SQL for each case, in order: the source load, every stored answer's
    capture and, unless the case is declared empty, the parcel 1 Difference fact after the staged
    setup."""
    texts = []
    for _, inset, declared_empty in CASES:
        texts.append(capture.load_sql(_sources()))
        texts += [capture.stage_sql(setup, view, FIELDS[answer], PG_TYPES[answer], schema(answer))
                  for answer, setup, view in _captures(inset, root)]
        if not declared_empty:
            texts.append(f"{sql_asset('staged.sql', inset, root)}\n{FACT_SQL}")
    return "\n".join(texts) + "\n"


def _check_case(name: str, empty: bool, tables: dict[str, pa.Table], fact: bool | None) -> None:
    if _bag(tables["final"]) != _bag(tables["complete"]):
        raise ValueError(f"{name}: complete and staged answer rows differ")
    if _ids(tables["bounds"], "parcel_count") != [4] or _ids(tables["study"], "parcel_count") != [4]:
        raise ValueError(f"{name}: source bounds association differs")
    if _ids(tables["exclusion_inputs"], "exclusion_id") != [1, 2] or \
            _ids(tables["exclusion_union"], "exclusion_count") != [2] or \
            _ids(tables["station_buffers"], "station_id") != [1, 2, 3]:
        raise ValueError(f"{name}: exclusion or station association differs")
    source_exclusions = pq.read_table(inputs.TINY / "exclusion_zones.parquet").to_pylist()
    if sorted(tables["exclusion_inputs"].to_pylist(), key=lambda row: row["exclusion_id"]) != [
            {"exclusion_id": row["exclusion_id"], "exclusion_type": row["exclusion_type"],
             "geometry": row["geometry"]} for row in source_exclusions]:
        raise ValueError(f"{name}: exclusion payload or WKB differs from source")
    final = tables["final"]
    if empty:
        if any(tables[stage].num_rows for stage in ("clipped", "suitable", "final", "complete", *CONTROLS)) or fact is not None:
            raise ValueError(f"{name}: declared empty answer differs")
    else:
        if (_ids(final, "parcel_id") != [1, 2, 3] or
                _ids(tables["suitable"], "parcel_id") != [1, 2, 3, 6] or
                _ids(tables["clipped"], "parcel_id") != [1, 2, 3, 6] or
                _ids(tables["wrong_difference"], "parcel_id") != [1, 1, 2, 2, 3, 3] or
                _ids(tables["wrong_join"], "parcel_id") != [1, 1, 2, 2, 3, 3]):
            raise ValueError(f"{name}: parcel occurrence discriminator differs")
        suitable = {row["parcel_id"]: row["geometry"] for row in tables["suitable"].to_pylist()}
        if (any(row["geometry"] != suitable[row["parcel_id"]] for row in final.to_pylist()) or
                _bag(final) == _bag(tables["wrong_difference"]) or
                _bag(final) == _bag(tables["wrong_join"]) or fact is not False):
            raise ValueError(f"{name}: full Difference or existential join discriminator differs")
        wrong_piece = [row["geometry"] for row in tables["wrong_difference"].to_pylist()
                       if row["parcel_id"] == 1]
        if len(wrong_piece) != 2 or suitable[1] in wrong_piece:
            raise ValueError(f"{name}: parcel 1 pairwise Difference geometry differs")
    _check_geometry(name, tables)


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    source = inputs.check(inputs.TINY)
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "parameters", "parameter_sha256",
                                                     "space", "cases", "comparison", "rows_sha256"} or
            manifest["generator"] != "tools/pilot_site_file_fixture.py"):
        raise ValueError("site catalogue identity differs")
    expected = {"complete.sql", "staged.sql", *(f"{case}-{answer}.parquet"
                for case, *_ in CASES for answer in ANSWERS)}
    oracle_manifest.check(root, manifest, names=expected, inputs=SHARED_INPUTS, capture=lambda: capture_sql(root))
    sql_asset("complete.sql", DEFAULT_INSET, root)
    sql_asset("staged.sql", DEFAULT_INSET, root)
    if (manifest["parameters"] != source["parameters"] or manifest["space"] != source["space"] or
            manifest["parameter_sha256"] != digest(json.dumps(source["parameters"], sort_keys=True,
                                                       separators=(",", ":")).encode()) or
            manifest["comparison"] != {"rows": "unordered full typed row multiset, exact scalars and WKB",
                                       "geometry": "PostGIS ST_Equals for parcel 1 pairwise Difference control"}):
        raise ValueError("site parameter or comparison contract differs")
    answer_tables = {}
    for case, definition in zip(manifest["cases"], CASES):
        name, inset, empty = definition
        if (set(case) != {"name", "inset_fraction", "declared_empty", "rows",
                         "parcel_1_pairwise_equals_union_difference"} or
                (case["name"], case["inset_fraction"], case["declared_empty"]) != definition or
                set(case["rows"]) != set(ANSWERS)):
            raise ValueError("site case contract differs")
        tables = {}
        for answer in ANSWERS:
            file = f"{name}-{answer}.parquet"
            table = pq.read_table(root / file)
            if (not table.schema.equals(schema(answer), check_metadata=True) or
                    table.num_rows != case["rows"][answer] or
                    any(row["geometry"] is None for row in table.to_pylist())):
                raise ValueError(f"{file}: answer schema, NULL or count differs")
            tables[answer] = table
            answer_tables[file] = table
        _check_case(name, empty, tables, case["parcel_1_pairwise_equals_union_difference"])
    if capture.answer_digest(answer_tables) != manifest["rows_sha256"]:
        raise ValueError("site answer rows differ from their recorded digest")
    return manifest
