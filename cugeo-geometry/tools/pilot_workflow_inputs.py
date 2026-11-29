#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate and check planar SRID 0 GeoParquet inputs for four GIS pilots.

Coordinates are XY in donor coordinate units. The GeoParquet null CRS is
explicit: no geographic datum or metric unit is asserted. Source IDs identify
rows, including NULL and EMPTY geometries. Input preparation runs on the host.
Owns `tests/fixtures/pilot-workflow-inputs/*.parquet` and `inputs.json` there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wkb_emptiness_file_fixture as wkb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "tests/fixtures/pilot-workflow-inputs"
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2", "path": "benchmarks/shootout"}
PARAMETERS = {"study_area_inset_fraction": 0.2, "site_transit_radius": 200.0,
              "gap_transit_radius": 125.0, "gap_centroid_radius": 35.0,
              "network_radius": 25.0, "buffer_segments_per_quadrant": 8}
LAYERS = {
    "parcels": ("parcel_id", None, ["Polygon"]),
    "zones": ("zone_id", ("zone_type", pa.int32()), ["Polygon"]),
    "buildings": ("building_id", None, ["Polygon"]),
    "exclusion_zones": ("exclusion_id", ("exclusion_type", pa.int32()), ["Polygon"]),
    "transit": ("station_id", None, ["Point"]),
    "network": ("segment_id", None, ["LineString"]),
    "admin_boundary": ("admin_id", ("admin_name", pa.string()), ["Polygon"]),
}
VARIANTS = {"buildings_all_served": "buildings", "buildings_empty": "buildings"}


def schema(layer: str, *, repaired_scale: bool = False) -> pa.Schema:
    if type(repaired_scale) is not bool:
        raise ValueError("repaired_scale must be bool")
    base = VARIANTS.get(layer, layer)
    key, payload, kinds = LAYERS[base]
    fields = [pa.field(key, pa.int64(), nullable=False)]
    if payload:
        fields.append(pa.field(*payload, nullable=False))
    fields.append(pa.field("geometry", pa.binary(), nullable=True))
    if repaired_scale and base in {"zones", "exclusion_zones"}:
        kinds = ["Polygon", "MultiPolygon"]
    geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {
        "geometry": {"encoding": "WKB", "geometry_types": kinds, "crs": None}}}
    space = {"srid": 0, "axes": ["x", "y"], "units": "coordinate units"}
    return pa.schema(fields, metadata={b"geo": _json(geo), b"cugeo:space": _json(space)})


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _square(x0: float, y0: float, x1: float, y1: float) -> bytes:
    return wkb.polygon([wkb.square(x0, y0, x1, y1)])


def tiny_rows():
    parcels = [
        (1, _square(-10, -10, 10, 10)),
        (2, wkb.polygon([wkb.square(20, 20, 30, 30),
                         list(reversed(wkb.square(23, 23, 27, 27)))])),
        (3, _square(10, -2, 14, 2)), (4, None), (5, wkb.polygon([])),
        (6, _square(400, 400, 410, 410)),
    ]
    zones = [(-5, -5, 5, 5), (0, 0, 8, 8), (10, 10, 12, 12),
             (23, 23, 27, 27), (20, 22, 23, 28), (24, 24, 26, 26)]
    buildings = [(1, _square(-2, -2, 0, 0)), (2, _square(402, 402, 404, 404)),
                 (3, _square(800, 800, 802, 802)), (4, None), (5, wkb.polygon([]))]
    return {
        "parcels": [{"parcel_id": i, "geometry": g} for i, g in parcels],
        "zones": [{"zone_id": i + 1, "zone_type": i % 4, "geometry": _square(*box)}
                  for i, box in enumerate(zones)],
        "buildings": [{"building_id": i, "geometry": g} for i, g in buildings],
        "buildings_all_served": [{"building_id": 1, "geometry": buildings[0][1]}],
        "buildings_empty": [],
        "exclusion_zones": [{"exclusion_id": i + 1, "exclusion_type": i % 3,
                             "geometry": _square(*box)} for i, box in
                            enumerate([(-8, -8, 1, 1), (-1, -1, 8, 8)])],
        "transit": [{"station_id": i + 1, "geometry": wkb.point(xy)} for i, xy in
                    enumerate([(-1, -1), (1, 1), (900, 900)])],
        "network": [{"segment_id": i + 1, "geometry": wkb.line(points)} for i, points in
                    enumerate([[(-10, 0), (10, 0)], [(0, -10), (0, 10)], [(400, 400), (410, 410)]])],
        "admin_boundary": [{"admin_id": 1, "admin_name": "Region A",
                            "geometry": _square(-15, -15, 600, 600)}],
    }


def _write_rows(path: Path, layer: str, rows):
    pq.write_table(pa.Table.from_pylist(rows, schema=schema(layer)), path)
    return {"rows": len(rows), "non_null_geometry": sum(r["geometry"] is not None for r in rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def generate(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    files = {name: _write_rows(root / f"{name}.parquet", name, data)
             for name, data in tiny_rows().items()}
    contract = {"donor": DONOR,
        "parameters": PARAMETERS,
        "space": {"srid": 0, "axes": ["x", "y"], "units": "coordinate units"},
        "layers": {name: {"path": f"{name}.parquet", "id": LAYERS[VARIANTS.get(name, name)][0],
                          "fields": [(f.name, str(f.type), f.nullable) for f in schema(name)],
                          **info} for name, info in files.items()}}
    encoded = _json(contract)
    (root / "inputs.json").write_bytes(encoded + b"\n")
    return json.loads(encoded)


def check(root: Path):
    contract = json.loads((root / "inputs.json").read_text())
    if set(contract) != {"donor", "parameters", "space", "layers"}:
        raise ValueError("input catalog contract differs")
    expected = set(LAYERS) | set(VARIANTS)
    if set(contract["layers"]) != expected or {p.name for p in root.iterdir()} != {
            "inputs.json", *(f"{name}.parquet" for name in expected)}:
        raise ValueError("missing or extra input layer")
    if (contract["space"] != {"srid": 0, "axes": ["x", "y"], "units": "coordinate units"}
            or contract["donor"] != DONOR
            or contract["parameters"] != PARAMETERS):
        raise ValueError("coordinate contract differs")
    for name, info in contract["layers"].items():
        if (set(info) != {"path", "id", "fields", "rows", "non_null_geometry", "sha256"}
                or info["path"] != f"{name}.parquet" or info["id"] != LAYERS[VARIANTS.get(name, name)][0]
                or info["fields"] != [list((f.name, str(f.type), f.nullable))
                                       for f in schema(name)]):
            raise ValueError(f"{name}: layer contract differs")
        path = root / info["path"]
        pf = pq.ParquetFile(path)
        if not pf.schema_arrow.equals(schema(name), check_metadata=True):
            raise ValueError(f"{name}: schema or CRS differs")
        table = pf.read()
        ids = table.column(LAYERS[VARIANTS.get(name, name)][0]).to_pylist()
        if len(ids) != len(set(ids)) or None in ids:
            raise ValueError(f"{name}: source IDs differ")
        if (len(ids) != info["rows"] or table.column("geometry").null_count !=
                len(ids) - info["non_null_geometry"] or
                hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]):
            raise ValueError(f"{name}: content differs")
    expected_rows = tiny_rows()
    for name in expected:
        if pq.read_table(root / f"{name}.parquet").to_pylist() != expected_rows[name]:
            raise ValueError(f"{name}: discriminator differs")
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["materialize", "validate"])
    parser.add_argument("--root", type=Path, default=TINY)
    args = parser.parse_args()
    result = generate(args.root) if args.mode == "materialize" else check(args.root)
    print(json.dumps({"layers": {
        name: {"rows": row["rows"], "non_null_geometry": row["non_null_geometry"],
               "sha256": row["sha256"]} for name, row in result["layers"].items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
