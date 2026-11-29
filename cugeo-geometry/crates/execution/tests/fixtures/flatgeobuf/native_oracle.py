#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derive expected_native.tsv, the C++-readable oracle of the native
FlatGeobuf source test, from expected.json (itself checked against GDAL by
generate.py --check-gdal).

Usage (from the project root; Python only through uv)::

    uv run python crates/execution/tests/fixtures/flatgeobuf/native_oracle.py
    uv run python .../native_oracle.py --check   # compare with the committed file
    uv run python .../native_oracle.py --geometry-only --check

``--geometry-only`` owns ``expected_geometry.tsv``: ordered id and full ISO
WKB rows of ``multipolygons_noindex.fgb``, with ``null`` for NULL geometry,
encoded independently from the GDAL-checked feature coordinates. It leaves
``expected_native.tsv`` unchanged.

Lines (tab-separated):

``value FILE ROW COLUMN CELL``
    Property cell of a full-scan read. CELL is ``null``, ``i:<int>``,
    ``b:0|1``, ``f:<16 hex digits of the little-endian binary64>`` or
    ``s:<hex of the UTF-8 or binary bytes>``.
``error FILE COLUMN ROW``
    Projecting COLUMN fails naming feature ROW (a ULong above INT64_MAX).
``geometry FILE ROWS PARTS RINGS VERTICES FAMILY_MASK AXES_MASK``
    Full-scan decode of a region file (CUGEO_GEOMETRY_CUDA_ANY): normalized layout counts.
``points FILE ROWS FAMILY_MASK AXES_MASK``
    Full-scan decode of a Point file.
``select FILE XMIN YMIN XMAX YMAX IDS``
    A bounding-box selection and the comma-separated id cells of the
    selected rows in file order: with an index, the features whose bbox
    intersects the closed box; without, every feature (a full scan).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

FAMILY = {
    "POINT": 1,
    "LINESTRING": 2,
    "POLYGON": 3,
    "MULTIPOINT": 4,
    "MULTILINESTRING": 5,
    "MULTIPOLYGON": 6,
}


def parse_wkt(wkt: str):
    """(family, nested coordinate lists) of GDAL-style WKT; None coords for EMPTY."""
    match = re.match(r"^([A-Z]+)(?: (Z|M|ZM))? (.*)$", wkt)
    assert match, wkt
    family = FAMILY[match.group(1)]
    body = match.group(3)
    if body == "EMPTY":
        return family, None
    tokens = re.findall(r"\(|\)|,|[^(),]+", body)
    position = 0

    def parse():
        nonlocal position
        if tokens[position] == "(":
            position += 1
            items = []
            while True:
                items.append(parse())
                if tokens[position] == ",":
                    position += 1
                    continue
                assert tokens[position] == ")"
                position += 1
                return items
        value = tokens[position].strip()
        position += 1
        if value == "EMPTY":
            return []
        return [float(v) for v in value.split()]

    return family, parse()


def counts(family: int, coords) -> tuple[int, int, int]:
    """(parts, rings, vertices) of one row in the normalized region layout."""
    if coords is None or family == 1:
        return 0, 0, 0
    if family == 2:
        return (1, 1, len(coords)) if coords else (0, 0, 0)
    if family == 3:
        rings = [r for r in coords]
        return (1, len(rings), sum(len(r) for r in rings)) if rings else (0, 0, 0)
    if family == 4:
        return len(coords), len(coords), len(coords)
    if family == 5:
        lines = [line for line in coords if line]
        return len(lines), len(lines), sum(len(line) for line in lines)
    if family == 6:
        polygons = [p for p in coords if p]
        return (
            len(polygons),
            sum(len(p) for p in polygons),
            sum(len(r) for p in polygons for r in p),
        )
    raise AssertionError(family)


def cell(kind: int, value) -> str:
    if value is None:
        return "null"
    if kind == 2:
        return "b:1" if value else "b:0"
    if kind in (0, 1, 3, 4, 5, 6, 7):
        return f"i:{int(value)}"
    if kind == 8:
        return f"i:{int(value)}"
    if kind in (9, 10):
        return "f:" + struct.pack("<d", float(value)).hex()
    if kind in (11, 12, 13):
        return "s:" + value.encode("utf-8").hex()
    if kind == 14:
        return "s:" + value
    raise AssertionError(kind)


def intersects(bbox, box) -> bool:
    return not (bbox[2] < box[0] or bbox[3] < box[1] or bbox[0] > box[2] or bbox[1] > box[3])


SELECTIONS = {
    "points.fgb": [(10.0, 10.0, 40.0, 30.0), (93.3183, 8.0067, 93.3183, 8.0067), (-50.0, -50.0, -10.0, -10.0)],
    "points_noindex.fgb": [(10.0, 10.0, 40.0, 30.0)],
    "grid_indexed.fgb": [(100.0, 100.0, 180.0, 160.0), (0.0, 0.0, 1000.0, 1000.0), (500.0, 500.0, 500.0, 500.0)],
    "multipolygons.fgb": [(5.0, 5.0, 6.0, 6.0), (-1.0, -1.0, 0.0015, 0.0015), (200.0, 200.0, 300.0, 300.0)],
    "polygons_z.fgb": [(50.0, -60.0, 60.0, -55.0)],
    "multilines_m.fgb": [(-6.0, -7.0, -3.0, -4.0)],
    "mixed_regions.fgb": [(100.0, 0.0, 115.0, 5.0)],
}


def render() -> str:
    data = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
    out: list[str] = []
    for name, fixture in sorted(data["fixtures"].items()):
        header = fixture["header"]
        features = fixture["features"]
        axes = 1 << ((1 if header["has_z"] else 0) | (2 if header["has_m"] else 0))
        for column in header["columns"]:
            failed = False
            for row, feature in enumerate(features):
                value = feature["properties"][column["name"]]
                if column["type"] == 8 and value is not None and int(value) > 2**63 - 1:
                    out.append(f"error\t{name}\t{column['name']}\t{row}")
                    failed = True
                    break
            if failed:
                continue
            for row, feature in enumerate(features):
                value = feature["properties"][column["name"]]
                out.append(f"value\t{name}\t{row}\t{column['name']}\t{cell(column['type'], value)}")
        mask = 0
        totals = [0, 0, 0]
        for feature in features:
            if feature["wkt"] is None:
                continue
            family, coords = parse_wkt(feature["wkt"])
            if header["geometry_type"] != 0:
                assert family == header["geometry_type"], (name, feature["wkt"])
            mask |= 1 << (family - 1)
            parts, rings, vertices = counts(family, coords)
            totals = [totals[0] + parts, totals[1] + rings, totals[2] + vertices]
        if name.startswith("corrupt") or name == "truncated.fgb":
            continue
        if mask == 1:
            out.append(f"points\t{name}\t{len(features)}\t{mask}\t{axes}")
        elif not mask & 1:
            out.append(f"geometry\t{name}\t{len(features)}\t{totals[0]}\t{totals[1]}\t{totals[2]}\t{mask}\t{axes}")
        for box in SELECTIONS.get(name, []):
            indexed = header["index_node_size"] != 0
            ids = [
                cell(5, feature["properties"]["id"])
                for feature in features
                if not indexed or (feature["bbox"] is not None and intersects(feature["bbox"], box))
            ]
            text = "\t".join(repr(v) for v in box)
            out.append(f"select\t{name}\t{text}\t{','.join(ids)}")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--geometry-only", action="store_true",
                        help="derive only the full XY multipolygon rows, including NULL and EMPTY")
    args = parser.parse_args()
    if args.geometry_only:
        text = geometry_rows()
        target = HERE / "expected_geometry.tsv"
        if args.check:
            if target.read_text() != text:
                sys.exit("expected_geometry.tsv differs from the GDAL-checked features")
            print("expected_geometry.tsv matches the GDAL-checked features")
        else:
            target.write_text(text)
        return
    text = render()
    target = HERE / "expected_native.tsv"
    if args.check:
        if target.read_text(encoding="utf-8") != text:
            sys.exit("expected_native.tsv differs from expected.json")
        print("expected_native.tsv matches expected.json")
        return
    target.write_text(text, encoding="utf-8")


def geometry_rows() -> str:
    """ISO WKB of the GDAL-checked XY multipolygons, independent of native layout counts."""
    def polygon(rings):
        return (struct.pack("<BII", 1, 3, len(rings)) +
                b"".join(struct.pack("<I", len(ring)) +
                         b"".join(struct.pack("<2d", *xy) for xy in ring) for ring in rings))

    data = json.loads((HERE / "expected.json").read_text())
    features = data["fixtures"]["multipolygons_noindex.fgb"]["features"]
    if not features:
        raise ValueError("empty full-geometry corpus")
    out = []
    for feature in sorted(features, key=lambda row: row["properties"]["id"]):
        if feature["wkt"] is None:
            value = "null"
        else:
            family, polygons = parse_wkt(feature["wkt"])
            if family != 6:
                raise ValueError("expected XY MultiPolygon")
            polygons = polygons or []
            value = (struct.pack("<BII", 1, family, len(polygons)) +
                     b"".join(polygon(rings) for rings in polygons)).hex()
        out.append(f"{feature['properties']['id']}\t{value}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
