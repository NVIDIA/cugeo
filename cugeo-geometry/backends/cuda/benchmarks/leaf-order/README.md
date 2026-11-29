<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

Prepared-tree leaf-order measurement
====================================

`cugeo_geometry_cuda_preparation_leaf_order` measures how the leaf order of the
prepared bounds tree (`contracts/prepared-tree.md`) prunes point queries. It is
a proof client (`cugeo_geometry_cuda_preparation_query_target`): it prepares regions with
`cugeo_geometry_cuda_rt_prepare_zones`, reads the session's tree, order and bounds through
`src/runtime/query_internal.h`, and queries with `cugeo_geometry_cuda_rt_execute_counts`.
The leaf order is the one the build compiles, so a comparison of two orders
runs the program built from each and compares their output.

## Workloads

Region sets, each prepared once per run:

| Name | Regions |
| --- | --- |
| `uniform-<rows>` | Octagons with centres uniform in a 1000 x 1000 square and radii near the mean centre spacing, so the regions cover the square about once |
| `clustered-<rows>` | Smaller octagons around 64 Gaussian cluster centres of standard deviation 20 |
| `skewed-<rows>` | Octagons whose centre density falls as x^(-2/3), with Pareto(1.5) radii capped at 250, so a few large regions overlap many small ones |
| `wkb-file` | The WKB Polygon and MultiPolygon rows of the first Binary column of an Arrow IPC file (`--file`), NULL rows as NULL and rows without rings as EMPTY |

Rows are 100,000 and 1,000,000 (3,000 and 40,000 with `--smoke`). With base
seed S (`--seed`, default 1685), the synthetic sets take seeds S to S + 5 in
the table's order, uniform-100000 first, and the *j*th `--file` (from 0) takes
S + 6 + *j*, so no set's data depend on the other arguments. A set's point sets
are seeded from its seed. `workloads.h` makes each random draw its own statement
and uses no standard distribution, so a seed gives the same draw sequence under
every conforming compiler and standard library. The target compiles host code
with `-ffp-contract=off`, so no multiply-add is fused. The data also depend on
the math library's `cos`, `sin`, `log` and `pow`, which may round differently
on another platform. Every region-set record prints its seed and `data_digest`,
the check that two builds generated the same data. Four point sets query each
region set:

| Name | Points |
| --- | --- |
| `sparse-*` | a quarter of the nonempty regions, at least 16,384 |
| `dense-*` | four per nonempty region |
| `*-in` | uniform inside the envelope of a uniformly chosen nonempty region, so the points follow the regions' density |
| `*-out` | uniform over the union of the envelopes |

## Checks

- The program walks the device-built tree on the device with the product's
  `tree_box`, `next_node`, `point_box` and `overlaps`, as `match_step` does. A
  node is visited when its box is tested; an overlapping leaf is met.
- A host model walks the downloaded tree with an explicit stack for the
  first 65,536 points of each set. Its visits and leaves met must equal the
  device walk's over the same points.
- Every query's `candidate_pairs` must equal the device walk's leaves met.
- Repeated queries must return the same rows: their digest covers the
  output count and the output ids, validity and counts in output order.

A failed check exits 1.

## Reproducing the contract's figures

The node-visit figures in `contracts/prepared-tree.md` come from base seeds
1685 and 1785, with SpatialBench SF1 zones as the one `--file` of the 1685
run. Node visits are deterministic, so one run of each build is enough:

```
cugeo_geometry_cuda_preparation_leaf_order --runs 1 --prepare-runs 1 --file <zones.arrow>
cugeo_geometry_cuda_preparation_leaf_order --runs 1 --prepare-runs 1 --seed 1785
```

`<zones.arrow>` holds the `z_boundary` column of the SF1 zone table, generated
by apache/sedona-spatialbench at 8e44bddd7c9c, as one Arrow IPC Binary column in
one uncompressed record batch. This command writes it from the generator's
`zone.parquet`:

```
uv run --no-project --with pyarrow --with 'numpy>=2' python -I -c '
import sys, pyarrow as pa, pyarrow.parquet as pq
v = pq.read_table(sys.argv[1], columns=["z_boundary"]).column(0).combine_chunks().cast(pa.binary())
t = pa.table({"z_boundary": v})
with pa.ipc.new_file(sys.argv[2], t.schema) as w: w.write_table(t, max_chunksize=len(t))
' zone.parquet zones.arrow
```

The Morton figures run the same commands in a build of this harness whose
`spatial_sort_key` (`src/runtime/query_kernels.cuh`) is the Morton code of the
same quantized centres.

## Output

One JSON object per line after `CTEST_FULL_OUTPUT`: the device and settings,
then for each region set its seed, `data_digest` (FNV-1a over its coordinates,
offsets and row states), its preparation (`prepare_ms`, the host wall time of
`cugeo_geometry_cuda_rt_prepare_zones`; `index_ms`, its bounds, key, sort and tree phase)
and, for each point set, `visits_per_query`, `leaves_per_query`,
`rows_digest`, `query_ms` (the host wall time of `cugeo_geometry_cuda_rt_execute_counts`)
and `matching_ms` (its traversal and refinement phase). Each timed list
follows one untimed warm-up. Queries use a 1,048,576-point tile and 65,536
work steps per launch; the memory cap is nine tenths of the free device
memory.

| Option | Default |
| --- | --- |
| `--runs N` | 3 timed queries per point set |
| `--prepare-runs N` | 5 timed preparations per region set |
| `--seed S` | 1685, the base seed |
| `--file PATH` | none; may repeat |
| `--smoke` | 3,000 and 40,000 rows, one timed run of each |

The ctests are `preparation_leaf_order_smoke` (`tier:nightly`, `--smoke`) and
`preparation_leaf_order_benchmark` (`tier:on-demand`, the defaults).
