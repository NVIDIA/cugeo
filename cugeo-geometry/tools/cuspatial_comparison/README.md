<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuGeo and cuSpatial point-in-polygon comparison

This tool measures raw point-in-polygon throughput over a synthetic planar grid. It compares cuGeo's
point-in-polygon join, which builds no quadtree, with cuSpatial's quadtree pipeline: `quadtree_on_points`,
`polygon_bounding_boxes`, `join_quadtree_and_bounding_boxes` and `quadtree_point_in_polygon`. Both sides
produce the (point, polygon) pairs of `ST_Within(point, polygon)` in device memory.

cuSpatial is archived at 25.04 and builds only for CUDA 12, so its side runs in a separate RAPIDS environment
that you pass as an interpreter. Nothing in this repository's build or uv projects depends on that
environment.

| File | Owns |
| --- | --- |
| `cells.tsv` | The grid: one-factor sweeps through the centre cell along each axis, the corners where a point quadtree should be strongest, and the boundary family |
| `grid.py` | Cell specs and deterministic input generation (numpy only, imported by both sides), input and pair digests, the sample of a cell |
| `workloads.py` | Exports a cell's sample as GeoArrow Parquet for the oracle and both sides, and reads it back |
| `cuspatial_side.py`, `cugeo_side.py` | One engine's process: it generates the cell on the device and times its iterations |
| `run.py` | The harness: one family, both sides alternating in ABAB order, one record per process |
| `check.py` | The checker: samples against the reference pairs the caller supplies, full size cuGeo against cuSpatial; it queries no reference |
| `report.py` | Timing tables, throughput against size and crossovers |

## Method

- **Same input.** Each process generates its cell chunk by chunk from counter-keyed Philox streams, so both
  sides hold bit-identical inputs. The checker requires the input digests the two sides report to be equal.
  Full-size inputs never touch disk; only samples are exported.
- **Device-resident.** Loading is untimed:
  - cuSpatial copies the points and polygons into device memory.
  - cuGeo registers its points and polygons as native GeoArrow through `Session.table_from_arrow`, which
    decodes them at registration.
- **Build and query.**
  - On cuSpatial, build is the points' extent, the quadtree and the polygons' bounding boxes. Query is the
    box join, the point-in-polygon test and the gather of original point ids.
  - On cuGeo, each iteration registers the polygons afresh and runs the pair query twice. The first run builds
    the region index; the second reuses it, as the registration's `index_hits` shows. Query is the second run;
    build is the first run minus the second.
  - Every iteration builds afresh on both sides.
- **Cold and warm.** Iteration 0 of each process is cold; later iterations are warm. `run.py` alternates the
  processes as cuSpatial, cuGeo, cuSpatial, cuGeo, and so on.
- **Memory.** cuSpatial runs on an RMM pool (`--allocator async` selects CUDA's stream-ordered allocator), and
  cuGeo runs on its own device pool. A cell that a side cannot hold is recorded as `out_of_memory` for that side.
  On cuSpatial's side, a cell longer than cuDF's int32 column size is recorded as `size_limit`, and one where
  `quadtree_point_in_polygon` returned point indices out of range as `invalid_output`.
- **Correctness.**
  - A cell's sample is its own points and polygons, chosen by id from the input the timed run generates: up to
    65,536 points in a window of the polygon grid, and every polygon whose bounding box meets the window, within
    1 MiB of WKB. Both sides run on that sample, and `check.py` regenerates it from the cell to check that it is
    a subset of the cell's input. `check.py` grades a sample against `postgis.parquet` beside it (`point_id`,
    `poly_id`), the pairs of a reference run that the caller supplies; it queries no reference.
  - At full size, `check.py` compares the two sides' pair counts and the pairs of every point whose id the
    cell's sample stride divides, as bags. A pair whose multiplicity differs between the sides stays UNDECIDED.

## Run

From `cugeo-geometry`, with `CUGEO_GEOMETRY_CUDF_LIBRARY` set:

```bash
tools/gpu_run --timeout 1800 -- \
  uv run python tools/cuspatial_comparison/run.py run --family shape --sample --out OUT \
  --cuspatial-python RAPIDS_PYTHON
tools/gpu_run --exclusive --timeout 1800 -- \
  uv run python tools/cuspatial_comparison/run.py run --family points --out OUT --cuspatial-python RAPIDS_PYTHON
uv run python tools/cuspatial_comparison/check.py --out OUT
uv run python tools/cuspatial_comparison/report.py --out OUT
```

`RAPIDS_PYTHON` is the interpreter of an environment that holds cuspatial, cudf and cupy. Use `--cugeo-env` or
`--cuspatial-env NAME=VALUE` to pass a variable to one side only.
