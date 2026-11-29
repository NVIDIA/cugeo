#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export a grid cell's reference sample (grid.py) as native GeoArrow Parquet, the input
both engines' sides run on.

`export_sample` writes a directory with `points.parquet` (`point_id` int64, `geom` planar `geoarrow.point`),
`polygons.parquet` (`poly_id` int64, `geom` planar `geoarrow.polygon`) and `manifest.json`: the spec of the
cell the rows come from, its predicate, the row counts and the subset digests (grid.subset_points_digest,
grid.polygons_digest) that each engine's run of the sample reports. The rows are the cell's own points and
polygons, by id. `read_sample` reads such a directory back, and `Source` is the input of one side's run: a
whole cell or a sample directory.

    workloads.py export --cell SPEC --out OUT [--budget BYTES]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuspatial_comparison import grid  # noqa: E402

XY = pa.struct([("x", pa.float64()), ("y", pa.float64())])


def geoarrow_field(name: str, typ: pa.DataType, extension: str) -> pa.Field:
    return pa.field(name, typ, nullable=False, metadata={b"ARROW:extension:name": extension.encode(),
                                                         b"ARROW:extension:metadata": b"{}"})


def point_array(x: np.ndarray, y: np.ndarray) -> pa.StructArray:
    return pa.StructArray.from_arrays([pa.array(x, pa.float64()), pa.array(y, pa.float64())], fields=list(XY))


def polygon_array(polys: grid.Polygons) -> pa.ListArray:
    rings = pa.LargeListArray.from_arrays(pa.array(polys.vertex_offsets, pa.int64()), point_array(polys.x, polys.y))
    return pa.LargeListArray.from_arrays(pa.array(polys.ring_offsets, pa.int64()), rings)


def points_table(ids: np.ndarray, x: np.ndarray, y: np.ndarray) -> pa.Table:
    return pa.Table.from_arrays([pa.array(ids, pa.int64()), point_array(x, y)], schema=pa.schema(
        [pa.field("point_id", pa.int64(), nullable=False), geoarrow_field("geom", XY, "geoarrow.point")]))


def polygons_table(polys: grid.Polygons) -> pa.Table:
    geom = polygon_array(polys)
    return pa.Table.from_arrays([pa.array(polys.ids, pa.int64()), geom], schema=pa.schema(
        [pa.field("poly_id", pa.int64(), nullable=False), geoarrow_field("geom", geom.type, "geoarrow.polygon")]))


def export_sample(cell: grid.Cell, point_ids: np.ndarray, poly_ids: np.ndarray, target: Path) -> dict:
    """Write the cell's points `point_ids` and polygons `poly_ids` (both sorted) to `target`."""
    target.mkdir(parents=True, exist_ok=True)
    xy = grid.points_at(cell, point_ids)
    polys = grid.select(grid.polygons(cell), poly_ids)
    pq.write_table(points_table(point_ids, xy[:, 0], xy[:, 1]), target / "points.parquet")
    pq.write_table(polygons_table(polys), target / "polygons.parquet")
    manifest = {"cell": cell.spec(), "predicate": cell.predicate, "points": len(point_ids),
                "polygons": len(polys.ids),
                "points_digest": grid.subset_points_digest(point_ids, xy[:, 0], xy[:, 1]),
                "polygons_digest": grid.polygons_digest(polys)}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


class NotASample(ValueError):
    """A directory not shaped as export_sample writes one."""


def read_sample(source: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, grid.Polygons]:
    """(manifest, point ids, x, y, polygons) of a sample directory; NotASample when it is not one, with
    integer ids and float64 coordinates exactly."""
    try:
        manifest = json.loads((source / "manifest.json").read_text())
        points = pq.ParquetFile(source / "points.parquet").read()
        shapes = pq.ParquetFile(source / "polygons.parquet").read()
    except (OSError, ValueError) as error:
        raise NotASample(f"{source}: not a sample ({error})") from error
    if (points.schema.field("point_id").type != pa.int64() or shapes.schema.field("poly_id").type != pa.int64()
            or points.schema.field("geom").type != XY):
        raise NotASample(f"{source}: ids are not int64 or points are not float64 x and y")
    geom = points.column("geom").combine_chunks()
    polygon = shapes.column("geom").combine_chunks()
    rings = polygon.values
    vertices = rings.values
    polys = grid.Polygons(shapes.column("poly_id").to_numpy(), np.asarray(polygon.offsets, np.int64),
                          np.asarray(rings.offsets, np.int64), vertices.field("x").to_numpy(),
                          vertices.field("y").to_numpy())
    return (manifest, points.column("point_id").to_numpy(), geom.field("x").to_numpy(), geom.field("y").to_numpy(),
            polys)


class Source:
    """The input of one side's run. `Source(cell)` is the whole cell, its points generated chunk by chunk;
    `Source(sample=DIR)` is a sample directory, its cell the one the manifest names. `chunks` yields (point ids,
    x, y), the ids int64, and sets `points_digest` once exhausted: grid.points_digest for a whole cell,
    grid.subset_points_digest for a sample. `polygons_digest` is grid.polygons_digest of `polygons`."""

    def __init__(self, cell: grid.Cell | None = None, sample: Path | None = None):
        if (cell is None) == (sample is None):
            raise ValueError("a source is a cell or a sample, not both or neither")
        self.sample = sample is not None
        if self.sample:
            manifest, self._ids, self._x, self._y, self.polygons = read_sample(sample)
            self.cell = grid.Cell.parse(manifest["cell"])
        else:
            self.cell, self.polygons = cell, grid.polygons(cell)
        self.points_digest: str | None = None
        self.polygons_digest = grid.polygons_digest(self.polygons)

    def point_count(self) -> int:
        return len(self._ids) if self.sample else self.cell.point_count()

    def point_ids(self, positions: np.ndarray) -> np.ndarray:
        """The ids of the points at `positions` in the order `chunks` yields them."""
        return self._ids[positions] if self.sample else positions

    def chunks(self) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.sample:
            yield self._ids, self._x, self._y
            self.points_digest = grid.subset_points_digest(self._ids, self._x, self._y)
            return
        digest = hashlib.sha256()
        for first, x, y in grid.point_chunks(self.cell):
            digest.update(np.ascontiguousarray(x, "<f8").tobytes())
            digest.update(np.ascontiguousarray(y, "<f8").tobytes())
            yield np.arange(first, first + len(x), dtype=np.int64), x, y
        self.points_digest = digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("export")
    command.add_argument("--cell", required=True, type=grid.Cell.parse)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--budget", type=int, default=1 << 20, help="WKB bytes (default: %(default)s)")
    args = parser.parse_args()
    point_ids, poly_ids = grid.sample_ids(args.cell, args.budget)
    manifest = export_sample(args.cell, point_ids, poly_ids, args.out / args.cell.spec())
    print(f"{manifest['cell']}\tpoints {manifest['points']}\tpolygons {manifest['polygons']}", flush=True)


if __name__ == "__main__":
    main()
