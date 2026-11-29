#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the pinned typed transit service gap workflow answers offline.

Inputs use planar SRID 0 XY coordinate units. Source stages retain nullable
WKB from the fixed input files; derived stages and the independent complete
statement were captured from the pinned reference. Rows are unordered
multisets with exact Int64 IDs, WKB and occurrence counts, except that
centroid Points compare within CENTROID's tolerance (1e-13 * max(1, M) per
ordinate for these rectangles, M the largest source magnitude;
backends/cuda/contracts/geometry-functions.md). Owns manifest.json
and <case>-<stage>.parquet under tests/fixtures/pilot-workflows/transit/ and
reads the authored complete.sql and staged.sql. `check_assets` uses no service:
it checks each case's typed answers against their contract, then the reference
identity, the stored files, the shared inputs and the capture SQL against the
manifest (tools/oracle_manifest.py), and raises on any difference.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry_makevalid_oracle as wkb_tree  # noqa: E402
import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import staged_sql  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/transit"
CASES = (("default", "buildings"),
         ("buildings_all_served", "buildings_all_served"),
         ("buildings_empty", "buildings_empty"))
CENTROID_RELATIVE = 1e-13
SOURCE_STAGES = ("admin_source", "building_source", "parcel_source", "station_source")
STAGES = ("admin_mask", "clip_raw", "clipped", "station_buffers", "served",
          "unserved", "centroids", "gap_buffers", "parcel_associations_raw",
          "parcel_associations", "final", "complete", "wrong_unserved",
          "wrong_centroids", "wrong_gap_buffers", "wrong_parcel_associations_raw",
          "wrong_parcel_associations", "wrong_final")
ANSWERS = (*SOURCE_STAGES, *STAGES)
FIELDS = {
    "admin_mask": (("admin_count", pa.int64()),),
    "clip_raw": (("building_id", pa.int64()),),
    "clipped": (("building_id", pa.int64()),),
    "station_buffers": (("station_id", pa.int64()),),
    "served": (("building_id", pa.int64()), ("station_id", pa.int64())),
    "unserved": (("building_id", pa.int64()),),
    "centroids": (("building_id", pa.int64()),),
    "gap_buffers": (("building_id", pa.int64()),),
    "parcel_associations_raw": (("building_id", pa.int64()), ("parcel_id", pa.int64())),
    "parcel_associations": (("building_id", pa.int64()), ("parcel_id", pa.int64())),
    "final": (("parcel_id", pa.int64()),),
    "wrong_unserved": (("building_id", pa.int64()), ("station_id", pa.int64())),
    "wrong_centroids": (("building_id", pa.int64()), ("station_id", pa.int64())),
    "wrong_gap_buffers": (("building_id", pa.int64()), ("station_id", pa.int64())),
    "wrong_parcel_associations_raw": (("building_id", pa.int64()), ("station_id", pa.int64()),
                                      ("parcel_id", pa.int64())),
    "wrong_parcel_associations": (("building_id", pa.int64()), ("station_id", pa.int64()),
                                  ("parcel_id", pa.int64())),
    "wrong_final": (("parcel_id", pa.int64()),),
}
FIELDS["complete"] = FIELDS["final"]
PG_TYPES = {stage: tuple("bigint" for _ in fields) + ("geometry",)
            for stage, fields in FIELDS.items()}
SOURCE_LAYER = {"admin_source": "admin_boundary", "building_source": "buildings",
                "parcel_source": "parcels", "station_source": "transit"}
SOURCE_FILES = ("inputs.json", "admin_boundary.parquet", "buildings.parquet",
                "buildings_all_served.parquet", "buildings_empty.parquet",
                "parcels.parquet", "transit.parquet")
INPUT_SHA256 = tuple(f"{inputs.TINY.relative_to(ROOT).as_posix()}/{name}" for name in SOURCE_FILES)
COMPARISON = {"rows": ("unordered full typed row multiset; exact IDs, WKB and occurrences, "
                     "centroid Points within 1e-13 * max(1, M) per ordinate"),
              "source": "nullable WKB input rows retained separately from derived PostGIS answers"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def schema(stage: str) -> pa.Schema:
    if stage in SOURCE_STAGES:
        return inputs.schema(SOURCE_LAYER[stage])
    geo = json.loads(inputs.schema("parcels").metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = (
        ["Point"] if stage in ("centroids", "wrong_centroids") else
        ["Polygon", "MultiPolygon"])
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[stage]]
    fields.append(pa.field("geometry", pa.binary(), nullable=False))
    metadata = dict(inputs.schema("parcels").metadata)
    metadata[b"geo"] = json.dumps(geo, sort_keys=True, separators=(",", ":")).encode()
    return pa.schema(fields, metadata=metadata)


def sql_asset(name: str, root: Path = FIXTURE) -> str:
    """Return authored ``name`` without its final semicolon.

    Raises ValueError unless the manifest under ``root`` records the file's
    sha256 and the file matches it, or when a radius or the buffer segment
    count differs from the shared parameter authority.
    """
    if name not in ("complete.sql", "staged.sql"):
        raise ValueError("undeclared transit SQL asset")
    data = (root / name).read_bytes()
    hashes = json.loads((root / "manifest.json").read_text()).get("sha256")
    if not isinstance(hashes, dict) or not isinstance(hashes.get(name), str):
        raise ValueError(f"{name}: the manifest records no sha256")
    if digest(data) != hashes[name]:
        raise ValueError(f"{name}: asset hash differs")
    sql = data.decode().strip().rstrip(";")
    radii = (("gap_transit_radius", 1), ("gap_centroid_radius", 1)) if name == "complete.sql" else (
        ("gap_transit_radius", 1), ("gap_centroid_radius", 2))
    for parameter, count in radii:
        value = str(inputs.PARAMETERS[parameter])
        if len(re.findall(rf"(?<![\w.]){re.escape(value)}(?![\w.])", sql)) != count:
            raise ValueError(f"{name}: {parameter} authority differs")
    segments = inputs.PARAMETERS["buffer_segments_per_quadrant"]
    if sql.count(f"quad_segs={segments}") != (2 if name == "complete.sql" else 3):
        raise ValueError(f"{name}: buffer segment authority differs")
    return sql


def stage_queries() -> tuple[tuple[str, str], ...]:
    """Return the authored staged.sql SELECTs in dependency order: the sources, then every
    stage but ``complete``."""
    return staged_sql.stage_queries(sql_asset("staged.sql"),
                                    (*SOURCE_STAGES, *(stage for stage in STAGES if stage != "complete")),
                                    prefix="transit_")


def source_tables(building_layer: str) -> dict[str, pa.Table]:
    return {stage: pq.read_table(inputs.TINY / f"{building_layer if stage == 'building_source' else layer}.parquet")
            for stage, layer in SOURCE_LAYER.items()}


def _sources(building_layer: str) -> tuple[capture.Source, ...]:
    source = source_tables(building_layer)
    admin = source["admin_source"].select(["admin_id", "geometry"])
    return (
        capture.Source("admin_boundary", admin, (("admin_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("buildings", source["building_source"],
                       (("building_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("parcels", source["parcel_source"],
                       (("parcel_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("transit", source["station_source"],
                       (("station_id", "bigint"), ("geometry", "bytea"))),
    )


def _captures(root: Path = FIXTURE) -> list[tuple[str, str]]:
    """Each stored derived answer of a case: its stage and setup SQL, in capture order."""
    staged = sql_asset("staged.sql", root)
    return [*((stage, staged) for stage in STAGES if stage != "complete"),
            ("complete", f"CREATE TEMP VIEW transit_complete AS {sql_asset('complete.sql', root)}")]


def capture_sql(root: Path = FIXTURE) -> str:
    """The recorded capture SQL, which the manifest's `capture_sha256` pins, for each case, in order: its
    source load, then every derived answer's capture. The relationship assertions store nothing and are left out."""
    return "\n".join(text for _, building_layer in CASES for text in (
        capture.load_sql(_sources(building_layer)),
        *(capture.stage_sql(setup, f"transit_{stage}", FIELDS[stage], PG_TYPES[stage], schema(stage))
          for stage, setup in _captures(root)))) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, _ in CASES]}}


def bag(table: pa.Table) -> Counter:
    return Counter(tuple(row.values()) for row in table.to_pylist())


def project(table: pa.Table, *columns: str) -> Counter:
    return Counter(tuple(row[column] for column in columns) for row in table.to_pylist())


def _xy(bits: list[str]) -> tuple[float, float]:
    point = tuple(struct.unpack(">d", bytes.fromhex(value))[0] for value in bits)
    if len(point) != 2 or not all(math.isfinite(value) for value in point):
        raise ValueError("expected finite planar coordinates")
    return point


def point_xy(blob: bytes) -> tuple[float, float]:
    if blob is None:
        raise ValueError("expected a non-NULL Point")
    family, axes, srid, value = wkb_tree.decode(blob.hex())
    if (family, axes, srid) != (1, 0, 0):
        raise ValueError("expected a planar Point")
    return _xy(value)


def polygon_ring(blob: bytes) -> tuple[tuple[float, float], ...]:
    if blob is None:
        raise ValueError("expected a non-NULL Polygon")
    family, axes, srid, rings = wkb_tree.decode(blob.hex())
    if (family, axes, srid) != (3, 0, 0) or len(rings) != 1:
        raise ValueError("expected a planar nonempty Polygon")
    ring = tuple(_xy(point) for point in rings[0])
    if len(ring) < 4 or ring[0] != ring[-1] or len(set(ring[:-1])) != len(ring) - 1:
        raise ValueError("expected a closed nonrepeating polygon ring")
    area = sum(x * ring[i + 1][1] - ring[i + 1][0] * y
               for i, (x, y) in enumerate(ring[:-1]))
    if area == 0:
        raise ValueError("expected a nonzero polygon area")
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for i in range(len(ring) - 1):
        for j in range(i + 2, len(ring) - 1):
            if i == 0 and j == len(ring) - 2:
                continue
            a, b, c, d = ring[i], ring[i + 1], ring[j], ring[j + 1]
            if (cross(a, b, c) * cross(a, b, d) <= 0 and
                    cross(c, d, a) * cross(c, d, b) <= 0):
                raise ValueError("crossed or touching polygon ring")
    return ring[:-1]


def same_cycle(actual: tuple, expected: tuple, tolerance: float = 0) -> bool:
    if len(actual) != len(expected):
        return False
    def equal(a, b):
        return all(abs(x - y) <= tolerance for x, y in zip(a, b))
    return any(all(equal(actual[(start + direction * i) % len(actual)], point)
                   for i, point in enumerate(expected))
               for start in range(len(actual)) for direction in (1, -1))


def circle(center: tuple[float, float], radius: float, segments: int) -> tuple:
    n = 4 * segments
    return tuple((center[0] + radius * math.cos(2 * math.pi * i / n),
                  center[1] + radius * math.sin(2 * math.pi * i / n)) for i in range(n))


def _line_crossing(ring: tuple, axis: int, value: float, minimum: float) -> float:
    matches = []
    for a, b in zip(ring, (*ring[1:], ring[0])):
        if (a[axis] - value) * (b[axis] - value) <= 0 and a[axis] != b[axis]:
            fraction = (value - a[axis]) / (b[axis] - a[axis])
            other = a[1 - axis] + fraction * (b[1 - axis] - a[1 - axis])
            if other > minimum:
                matches.append(other)
    if len(matches) != 1:
        raise ValueError("expected one parcel/circle boundary crossing")
    return matches[0]


def _check_case(name: str, tables: dict[str, pa.Table]) -> None:
    expected_source = source_tables(dict(CASES)[name])
    for stage in SOURCE_STAGES:
        if not tables[stage].equals(expected_source[stage], check_metadata=True):
            raise ValueError(f"{name}: {stage} source payload or WKB differs")
    for stage in STAGES:
        for row in tables[stage].to_pylist():
            if stage in ("centroids", "wrong_centroids"):
                point_xy(row["geometry"])
            else:
                polygon_ring(row["geometry"])
    admin_ring = polygon_ring(expected_source["admin_source"].to_pylist()[0]["geometry"])
    if project(tables["admin_mask"], "admin_count") != Counter({(1,): 1}):
        raise ValueError(f"{name}: admin mask differs")
    if not same_cycle(polygon_ring(tables["admin_mask"].to_pylist()[0]["geometry"]), admin_ring):
        raise ValueError(f"{name}: admin mask shape differs from source")
    if sorted(tables["station_buffers"].column("station_id").to_pylist()) != [1, 2, 3]:
        raise ValueError(f"{name}: station buffers differ")
    segments = inputs.PARAMETERS["buffer_segments_per_quadrant"]
    stations = {row["station_id"]: point_xy(row["geometry"])
                for row in expected_source["station_source"].to_pylist()}
    for row in tables["station_buffers"].to_pylist():
        if not same_cycle(polygon_ring(row["geometry"]),
                          circle(stations[row["station_id"]], inputs.PARAMETERS["gap_transit_radius"],
                                 segments), 1e-9):
            raise ValueError(f"{name}: station buffer shape differs from source point")
    nonempty = name == "default"
    clipped = [1, 2] if nonempty else [1] if name == "buildings_all_served" else []
    if (sorted(tables["clip_raw"].column("building_id").to_pylist()) != clipped or
            bag(tables["clip_raw"]) != bag(tables["clipped"])):
        raise ValueError(f"{name}: admin clipping identity or full rows differ")
    buildings = {row["building_id"]: row["geometry"]
                 for row in expected_source["building_source"].to_pylist()}
    clipped_rows = {row["building_id"]: row["geometry"]
                    for row in tables["clipped"].to_pylist()}
    for building_id, blob in clipped_rows.items():
        if not same_cycle(polygon_ring(blob), polygon_ring(buildings[building_id])):
            raise ValueError(f"{name}: clipped building shape differs from source")
    served = Counter({(1, 1): 1, (1, 2): 1}) if clipped else Counter()
    if project(tables["served"], "building_id", "station_id") != served:
        raise ValueError(f"{name}: served station multiplicity differs")
    for row in tables["served"].to_pylist():
        if row["geometry"] != clipped_rows[row["building_id"]]:
            raise ValueError(f"{name}: served building WKB differs from clipped")
    ids = [(2,)] if nonempty else []
    for stage in ("unserved", "centroids", "gap_buffers"):
        if sorted(project(tables[stage], "building_id").elements()) != ids:
            raise ValueError(f"{name}: {stage} unserved identity differs")
    for row in tables["unserved"].to_pylist():
        if row["geometry"] != clipped_rows[row["building_id"]]:
            raise ValueError(f"{name}: unserved building WKB differs from clipped")
    def center(building_id: int) -> tuple[float, float]:
        ring = polygon_ring(buildings[building_id])
        return (sum(x for x, _ in ring) / len(ring), sum(y for _, y in ring) / len(ring))
    def near_center(blob: bytes, building_id: int) -> bool:
        scale = max(1.0, *(abs(v) for xy in polygon_ring(buildings[building_id]) for v in xy))
        return all(abs(got - want) <= CENTROID_RELATIVE * scale
                   for got, want in zip(point_xy(blob), center(building_id)))
    for row in tables["centroids"].to_pylist():
        if not near_center(row["geometry"], row["building_id"]):
            raise ValueError(f"{name}: centroid differs from source rectangle")
    for row in tables["gap_buffers"].to_pylist():
        if not same_cycle(polygon_ring(row["geometry"]),
                          circle(center(row["building_id"]),
                                 inputs.PARAMETERS["gap_centroid_radius"], segments), 1e-9):
            raise ValueError(f"{name}: gap buffer shape differs from centroid")
    association = Counter({(2, 6): 1}) if nonempty else Counter()
    for stage in ("parcel_associations_raw", "parcel_associations"):
        if project(tables[stage], "building_id", "parcel_id") != association:
            raise ValueError(f"{name}: {stage} building/parcel association differs")
    if (bag(tables["parcel_associations_raw"]) != bag(tables["parcel_associations"]) or
            project(tables["parcel_associations"], "parcel_id", "geometry") != bag(tables["final"]) or
            bag(tables["final"]) != bag(tables["complete"])):
        raise ValueError(f"{name}: full raw, annotated, final or complete rows differ")
    if project(tables["final"], "parcel_id") != (Counter({(6,): 1}) if nonempty else Counter()):
        raise ValueError(f"{name}: primary parcel occurrence differs")
    source_parcels = {row["parcel_id"]: row["geometry"]
                      for row in expected_source["parcel_source"].to_pylist()}
    if nonempty and not same_cycle(polygon_ring(tables["final"].to_pylist()[0]["geometry"]),
                                   polygon_ring(source_parcels[6])):
        raise ValueError(f"{name}: primary parcel geometry differs from source parcel 6")
    if (project(tables["wrong_unserved"], "building_id", "station_id") != served or
            bag(tables["wrong_unserved"]) != bag(tables["served"])):
        raise ValueError(f"{name}: served-join control rows differ")
    wrong_pairs = Counter({(1, 1, parcel): 1 for parcel in (1, 2, 3)})
    wrong_pairs.update({(1, 2, parcel): 1 for parcel in (1, 2, 3)})
    wrong_pairs = wrong_pairs if clipped else Counter()
    for stage in ("wrong_centroids", "wrong_gap_buffers"):
        if project(tables[stage], "building_id", "station_id") != served:
            raise ValueError(f"{name}: {stage} served-join multiplicity differs")
    for row in tables["wrong_centroids"].to_pylist():
        if not near_center(row["geometry"], row["building_id"]):
            raise ValueError(f"{name}: wrong-control centroid differs from source rectangle")
    if clipped:
        wrong_circle = circle(center(1), inputs.PARAMETERS["gap_centroid_radius"], segments)
        for row in tables["wrong_gap_buffers"].to_pylist():
            if not same_cycle(polygon_ring(row["geometry"]), wrong_circle, 1e-9):
                raise ValueError(f"{name}: wrong-control gap buffer shape differs")
    for stage in ("wrong_parcel_associations_raw", "wrong_parcel_associations"):
        if project(tables[stage], "building_id", "station_id", "parcel_id") != wrong_pairs:
            raise ValueError(f"{name}: {stage} wrong association differs")
    wrong_final = Counter({(1,): 2, (2,): 2, (3,): 2}) if clipped else Counter()
    if (bag(tables["wrong_parcel_associations_raw"]) != bag(tables["wrong_parcel_associations"]) or
            project(tables["wrong_parcel_associations"], "parcel_id", "geometry") !=
            bag(tables["wrong_final"]) or
            project(tables["wrong_final"], "parcel_id") != wrong_final):
        raise ValueError(f"{name}: six full wrong served-join rows differ")
    if clipped:
        wrong = tables["wrong_parcel_associations"].to_pylist()
        for parcel_id in (1, 2, 3):
            matching = [row for row in wrong if row["parcel_id"] == parcel_id]
            if len(matching) != 2 or matching[0]["geometry"] != matching[1]["geometry"]:
                raise ValueError(f"{name}: wrong served-join duplicate WKB differs")
            if parcel_id in (1, 3) and not same_cycle(
                    polygon_ring(matching[0]["geometry"]), polygon_ring(source_parcels[parcel_id])):
                raise ValueError(f"{name}: wrong served-join parcel shape differs from source")
        family, axes, srid, rings = wkb_tree.decode(source_parcels[2].hex())
        if (family, axes, srid) != (3, 0, 0) or len(rings) != 2:
            raise ValueError("source parcel 2 is not the declared holed polygon")
        outer, hole = [tuple(_xy(point) for point in ring[:-1]) for ring in rings]
        low = min(x for x, _ in outer)
        inner = min(x for x, _ in hole)
        outer_cross = _line_crossing(wrong_circle, 0, low, low)
        inner_cross = _line_crossing(wrong_circle, 0, inner, inner)
        piece = ((inner, inner_cross), (inner, inner), (inner_cross, inner),
                 (outer_cross, low), (low, low), (low, outer_cross))
        if not same_cycle(polygon_ring(next(row["geometry"] for row in wrong
                                            if row["parcel_id"] == 2)), piece, 1e-9):
            raise ValueError(f"{name}: wrong served-join parcel 2 shape differs")
    if clipped and bag(tables["final"]) == bag(tables["wrong_final"]):
        raise ValueError(f"{name}: antijoin does not discriminate served join")


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    source = inputs.check(inputs.TINY)
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "parameters", "parameter_sha256",
                                                     "space", "comparison", "cases", "rows_sha256"} or
            manifest["generator"] != "tools/pilot_transit_file_fixture.py" or
            manifest["comparison"] != COMPARISON):
        raise ValueError("transit catalogue identity differs")
    sql_asset("complete.sql", root)
    sql_asset("staged.sql", root)
    if (manifest["parameters"] != source["parameters"] or manifest["space"] != source["space"] or
            manifest["parameter_sha256"] != digest(json.dumps(source["parameters"], sort_keys=True,
                                                       separators=(",", ":")).encode())):
        raise ValueError("transit source, parameter or coordinate contract differs")
    all_tables = {}
    for case, definition in zip(manifest["cases"], CASES):
        name, building_layer = definition
        if (set(case) != {"name", "building_layer", "rows"} or
                (case["name"], case["building_layer"]) != definition or
                set(case["rows"]) != set(ANSWERS)):
            raise ValueError("transit case catalogue differs")
        tables = {}
        for stage in ANSWERS:
            file = f"{name}-{stage}.parquet"
            table = pq.read_table(root / file)
            if (not table.schema.equals(schema(stage), check_metadata=True) or
                    table.num_rows != case["rows"][stage]):
                raise ValueError(f"{file}: typed schema or row count differs")
            tables[stage] = table
            all_tables[file] = table
        _check_case(name, tables)
    if sum(table.num_rows for table in all_tables.values()) == 0:
        raise ValueError("zero compared transit rows")
    if capture.answer_digest(all_tables) != manifest["rows_sha256"]:
        raise ValueError("transit full rows differ from captured PostGIS answers")
    oracle_manifest.check(root, manifest, names={"complete.sql", "staged.sql", *(
        f"{case}-{stage}.parquet" for case, _ in CASES for stage in ANSWERS)},
                          inputs=INPUT_SHA256, capture=lambda: capture_sql(root))
    return manifest

