#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuSpatial's side of the point-in-polygon comparison: one process, one cell, several timed iterations.

Runs in a RAPIDS environment that holds cuspatial, cudf and cupy (25.04 for the comparison), never in this
repository's uv projects; run.py starts it with that environment's interpreter, with
NUMBA_CUDA_USE_NVIDIA_BINDING=1. It generates the cell (grid.py) chunk by chunk into device memory, or reads
the sample directory --sample names (workloads.py), untimed, so the input is device-resident, and frees its
staging copy. --allocator selects RMM's device resource, which cupy
also allocates from: `pool` (default), an RMM pool, or `async`, CUDA's stream-ordered allocator. It then times
each iteration with a device synchronization at each boundary:

- build: the points' extent, `quadtree_on_points` and `polygon_bounding_boxes`; the extent's x and y columns
  are freed before the quadtree is built;
- query: `join_quadtree_and_bounding_boxes`, `quadtree_point_in_polygon` and the gather of original point ids,
  ending with the (point id, polygon) pairs in device memory.

Each iteration builds afresh. Iteration 0 is the process's cold run. After each iteration, untimed, it counts
the pairs and keeps those whose point id the cell's sample stride (grid.sample_stride, or --stride; 1 for a
sample, which keeps every pair) divides:
their digest goes in the record, and iteration 0's pairs are written to --pairs as Parquet (`point_id`,
`poly_id`).

Writes one JSON line to --record: `record` 1, `side` "cuspatial", the cell, `sample` (whether the input was a
sample of it), `status` (`ok`; `out_of_memory`
when the RMM allocator raised MemoryError, naming the phase; `size_limit` when loading raised OverflowError, as
cuDF does for a column longer than its int32 size type; `invalid_output` when `quadtree_point_in_polygon`
returned a point index the gather of original ids rejects), the input digests, the versions of cuspatial,
cudf, rmm and the environment's cuda-version, the quadtree parameters, and per iteration `build_ms`,
`query_ms`, `pairs` and `pair_digest`. --context is a JSON object copied into the record.

    cuspatial_side.py (--cell SPEC | --sample DIR) --record FILE --pairs FILE [--iterations K] [--max-depth D]
                      [--max-size S] [--allocator pool|async] [--stride N] [--context JSON]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cudf
import cupy
import cuspatial
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rmm
import rmm.allocators.cupy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuspatial_comparison import grid, workloads  # noqa: E402


def conda_version(name: str) -> str | None:
    found = glob.glob(os.path.join(sys.prefix, "conda-meta", f"{name}-[0-9]*.json"))
    return json.loads(Path(found[0]).read_text())["version"] if len(found) == 1 else None


class InvalidOutput(Exception):
    """quadtree_point_in_polygon returned a point index outside the quadtree's point indices."""


def sync() -> None:
    cupy.cuda.runtime.deviceSynchronize()


def load(source: workloads.Source) -> tuple[cuspatial.GeoSeries, cuspatial.GeoSeries]:
    n = source.point_count()
    xy = cupy.empty(2 * n, np.float64)
    first = 0
    for _, x, y in source.chunks():
        chunk = np.empty(2 * len(x))
        chunk[0::2], chunk[1::2] = x, y
        xy[2 * first:2 * (first + len(x))] = cupy.asarray(chunk)
        first += len(x)
    polys = source.polygons
    coords = np.empty(2 * len(polys.x))
    coords[0::2], coords[1::2] = polys.x, polys.y
    polygons = cuspatial.GeoSeries.from_polygons_xy(
        cudf.Series(coords), cudf.Series(polys.vertex_offsets.astype(np.int32)),
        cudf.Series(polys.ring_offsets.astype(np.int32)), cudf.Series(np.arange(len(polys.ids) + 1, dtype=np.int32)))
    points = cuspatial.GeoSeries.from_points_xy(cudf.Series(xy))
    del xy
    sync()
    return points, polygons


def iteration(points, polygons, args, point_ids, poly_ids, stride):
    sync()
    start = time.perf_counter()
    x, y = points.points.x, points.points.y
    x_min, x_max, y_min, y_max = float(x.min()), float(x.max()), float(y.min()), float(y.max())
    del x, y
    # The extent's maximum must map to cell 2^max_depth - 1, the last cell at max_depth: with a divisor of
    # 2^max_depth it maps one past it, and cuSpatial 25.04 then returns too few pairs, differently run to run.
    scale = max(x_max - x_min, y_max - y_min, np.finfo(np.float64).tiny) / ((1 << args.max_depth) - 1)
    point_indices, quadtree = cuspatial.quadtree_on_points(points, x_min, x_max, y_min, y_max, scale,
                                                           args.max_depth, args.max_size)
    boxes = cuspatial.polygon_bounding_boxes(polygons)
    sync()
    built = time.perf_counter()
    candidates = cuspatial.join_quadtree_and_bounding_boxes(quadtree, boxes, x_min, x_max, y_min, y_max, scale,
                                                            args.max_depth)
    found = cuspatial.quadtree_point_in_polygon(candidates, quadtree, point_indices, points, polygons)
    try:
        position = point_indices.take(found["point_index"]).reset_index(drop=True)
    except IndexError as error:
        raise InvalidOutput(str(error)) from error
    polygon = found["polygon_index"].reset_index(drop=True)
    sync()
    done = time.perf_counter()
    keep = (position % stride) == 0
    kept_points = point_ids(position[keep].to_numpy().astype(np.int64))
    kept_polys = poly_ids[polygon[keep].to_numpy()]
    return {"build_ms": 1e3 * (built - start), "query_ms": 1e3 * (done - built), "pairs": int(len(position)),
            "pair_digest": grid.pair_digest(kept_points, kept_polys)}, (kept_points, kept_polys)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--cell", type=grid.Cell.parse)
    given.add_argument("--sample", type=Path, help="a sample directory workloads.py exported, instead of a cell")
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=15)
    parser.add_argument("--max-size", type=int, default=128)
    parser.add_argument("--allocator", choices=("pool", "async"), default="pool")
    parser.add_argument("--stride", type=int, help="keep the pairs of point ids it divides (default: the cell's)")
    parser.add_argument("--context", type=json.loads, default={})
    args = parser.parse_args()
    if args.allocator == "pool":
        rmm.reinitialize(pool_allocator=True)
    else:
        rmm.mr.set_current_device_resource(rmm.mr.CudaAsyncMemoryResource())
    cupy.cuda.set_allocator(rmm.allocators.cupy.rmm_cupy_allocator)
    source = workloads.Source(args.cell, args.sample)
    stride = 1 if source.sample else args.stride or grid.sample_stride(source.cell)
    if source.sample and args.stride not in (None, 1):
        raise SystemExit("a sample keeps every pair: --stride must be 1 or absent")
    record = {"record": 1, "side": "cuspatial", "cell": source.cell.spec(), "sample": source.sample,
              "status": "ok", "context": args.context,
              "versions": {"cuspatial": cuspatial.__version__, "cudf": cudf.__version__, "rmm": rmm.__version__,
                           "cuda-version": conda_version("cuda-version")},
              "parameters": {"max_depth": args.max_depth, "max_size": args.max_size, "allocator": args.allocator},
              "sample_stride": stride, "iterations": []}
    phase = "load"
    try:
        points, polygons = load(source)
        record.update(points_digest=source.points_digest, polygons_digest=source.polygons_digest)
        for index in range(args.iterations):
            phase = f"iteration {index}"
            result, kept = iteration(points, polygons, args, source.point_ids, source.polygons.ids, stride)
            record["iterations"].append(result)
            if index == 0:
                pq.write_table(pa.table({"point_id": kept[0], "poly_id": kept[1]}), args.pairs)
    except MemoryError as error:
        record.update(status="out_of_memory", phase=phase, error=str(error))
    except OverflowError as error:
        if phase != "load":
            raise
        record.update(status="size_limit", phase=phase, error=str(error))
    except InvalidOutput as error:
        record.update(status="invalid_output", phase=phase, error=str(error))
    with args.record.open("a") as out:
        out.write(json.dumps(record, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
