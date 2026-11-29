#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuGeo's side of the point-in-polygon comparison: one process, one cell, several timed iterations.

Runs in this repository's uv project with `cugeo.geometry` and CUGEO_GEOMETRY_CUDF_LIBRARY. In one Session it registers
the cell's points (grid.py, streamed chunk by chunk as native GeoArrow points, so registration decodes them
once), or the points of the sample directory --sample names (workloads.py), untimed: the input is
device-resident. Each iteration registers the polygons afresh, untimed, as native GeoArrow polygons, then runs
the pair query twice on that registration:

    SELECT t.point_id, z.poly_id FROM t JOIN z ON ST_Within(t.geom, z.geom)

(ST_Intersects for a `b=intersects` cell). The first run builds the polygons' region index and keeps it on the
registration; the second reuses it, which the registration's `index_hits` must show. `query_ms` is the second
run and `build_ms` the first minus the second; with no index hit the split is unknown and both are null. Each run
ends with the pairs in device memory; `Session.sql` returns once they are. The first run's result is freed,
untimed, before the second starts, so one result is held at a time, as on cuSpatial's side. Iteration 0 is the
process's cold run.

After each iteration, untimed, it counts the pairs and keeps those whose point id the cell's sample stride
(grid.sample_stride, or --stride; 1 for a sample, which keeps every pair) divides: their digest goes in the
record, and iteration 0's pairs are written to --pairs as Parquet (`point_id`, `poly_id`).

Writes one JSON line to --record, shaped as cuspatial_side.py's with `side` "cugeo": `status` is
`out_of_memory` when a QueryError reports device memory exhausted, naming the phase; `versions` holds the
build identity's backend digest and component versions; each iteration also holds `first_ms` and `index_hits`.

    cugeo_side.py (--cell SPEC | --sample DIR) --record FILE --pairs FILE [--iterations K] [--stride N]
                  [--context JSON]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cugeo.geometry as geo
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuspatial_comparison import grid, workloads  # noqa: E402

XY = pa.struct([("x", pa.float64()), ("y", pa.float64())])
PREDICATES = {"within": "ST_Within", "intersects": "ST_Intersects"}


def geoarrow_field(name: str, typ: pa.DataType, extension: str) -> pa.Field:
    return pa.field(name, typ, nullable=False, metadata={b"ARROW:extension:name": extension.encode(),
                                                         b"ARROW:extension:metadata": b"{}"})


def point_reader(source: workloads.Source) -> pa.RecordBatchReader:
    schema = pa.schema([pa.field("point_id", pa.int64(), nullable=False),
                        geoarrow_field("geom", XY, "geoarrow.point")])

    def batches():
        for ids, x, y in source.chunks():
            geom = pa.StructArray.from_arrays([pa.array(x), pa.array(y)], fields=list(XY))
            yield pa.record_batch([pa.array(ids, pa.int64()), geom], schema=schema)

    return pa.RecordBatchReader.from_batches(schema, batches())


def polygon_table(polys: grid.Polygons) -> pa.Table:
    vertices = pa.StructArray.from_arrays([pa.array(polys.x), pa.array(polys.y)], fields=list(XY))
    rings = pa.ListArray.from_arrays(pa.array(polys.vertex_offsets, pa.int32()), vertices)
    geom = pa.ListArray.from_arrays(pa.array(polys.ring_offsets, pa.int32()), rings)
    schema = pa.schema([pa.field("poly_id", pa.int64(), nullable=False),
                        geoarrow_field("geom", geom.type, "geoarrow.polygon")])
    return pa.Table.from_arrays([pa.array(polys.ids, pa.int64()), geom], schema=schema)


def iteration(session, points, polygons, cell, stride):
    query = (f"SELECT t.point_id, z.poly_id FROM t JOIN z ON {PREDICATES[cell.predicate]}(t.geom, z.geom)")
    zones = session.table_from_arrow(polygons)
    try:
        start = time.perf_counter()
        first = session.sql(query, tables={"t": points, "z": zones})
        middle = time.perf_counter()
        first_pairs = len(first)
        del first
        resume = time.perf_counter()
        second = session.sql(query, tables={"t": points, "z": zones})
        done = time.perf_counter()
        hits = zones.stats()["geom"].index_hits
    finally:
        zones.release()
    if first_pairs != len(second):
        raise RuntimeError(f"the two runs of one iteration returned {first_pairs} and {len(second)} pairs")
    pairs = session.table_from_arrow(second)
    kept = session.sql(f"SELECT point_id, poly_id FROM r WHERE point_id % {stride} = 0",
                       tables={"r": pairs}).to_arrow()
    pairs.release()
    kept_points = kept.column("point_id").to_numpy().astype(np.int64)
    kept_polys = kept.column("poly_id").to_numpy().astype(np.int64)
    split = hits >= 1
    return {"build_ms": 1e3 * ((middle - start) - (done - resume)) if split else None,
            "query_ms": 1e3 * (done - resume) if split else None, "first_ms": 1e3 * (middle - start),
            "index_hits": hits, "pairs": len(second),
            "pair_digest": grid.pair_digest(kept_points, kept_polys)}, (kept_points, kept_polys)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--cell", type=grid.Cell.parse)
    given.add_argument("--sample", type=Path, help="a sample directory workloads.py exported, instead of a cell")
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--stride", type=int, help="keep the pairs of point ids it divides (default: the cell's)")
    parser.add_argument("--context", type=json.loads, default={})
    args = parser.parse_args()
    source = workloads.Source(args.cell, args.sample)
    stride = 1 if source.sample else args.stride or grid.sample_stride(source.cell)
    if source.sample and args.stride not in (None, 1):
        raise SystemExit("a sample keeps every pair: --stride must be 1 or absent")
    identity = geo.build_identity()
    record = {"record": 1, "side": "cugeo", "cell": source.cell.spec(), "sample": source.sample, "status": "ok",
              "context": args.context,
              "versions": {"backend_digest": identity.complete_backend_digest,
                           **{c.name: c.version for c in identity.components}},
              "parameters": {}, "sample_stride": stride,
              "iterations": []}
    phase = "load"
    try:
        with geo.Session() as session:
            points = session.table_from_arrow(point_reader(source))
            record.update(points_digest=source.points_digest, polygons_digest=source.polygons_digest)
            polygons = polygon_table(source.polygons)
            for index in range(args.iterations):
                phase = f"iteration {index}"
                result, kept = iteration(session, points, polygons, source.cell, stride)
                record["iterations"].append(result)
                if index == 0:
                    pq.write_table(pa.table({"point_id": kept[0], "poly_id": kept[1]}), args.pairs)
            points.release()
    except geo.QueryError as error:
        if not getattr(error, "device_memory_exhausted", False):
            raise
        record.update(status="out_of_memory", phase=phase, error=str(error))
    with args.record.open("a") as out:
        out.write(json.dumps(record, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
