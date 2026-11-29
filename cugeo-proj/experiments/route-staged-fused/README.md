<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Staged versus fused route execution

This directory holds a bounded measurement of three-dimensional route
execution. It compares the production staged path with one fused kernel. It is
a research fixture, not a supported surface, and it does not approve a fused
production path.

- Staged: `cugeo_proj_route_enqueue`. It launches a load kernel, one kernel
  per typed step, a store kernel and a validity kernel.
- Fused: `fused_route_kernel` in `runner.cu`. One thread per row calls the
  experimental `device_v1::transform` route function and writes the outputs,
  statuses, failure causes and validity in one launch.

Both paths read the same device input rows. Each writes its own output set of
the same layout: contiguous fp64 structure-of-arrays ordinates, one status
byte and one cause byte per row, and an output validity bitmap at bit offset
0. Both use 256 threads per block. Device route leases carry no projection
steps, so only routes without a projection step are measured.

## Shapes

`measure.py` defines the route directions in `SHAPES`:

| Shape | Route | Grid |
| --- | --- | --- |
| `geoid18-vertical-fwd`, `-inv` | EPSG:6318+5703 to and from EPSG:6319 | `us_noaa_g2018u0.tif` |
| `egm96-vertical-fwd`, `-inv` | EPSG:4326+5773 to and from EPSG:4979 | `us_nga_egm96_15.tif` |
| `geoid18-frame-fwd`, `-inv` | EPSG:6318+5703 to and from EPSG:9754, epoch 2010.0 | `us_noaa_g2018u0.tif` |
| `wgs84-geocentric-fwd` | EPSG:4979 to EPSG:4978 | none |
| `nodata-frame-fwd` | EPSG:6318+5703 to EPSG:9754 over Florida | synthetic grid with nodata cells |

Each corpus has 1,048,576 rows in a seeded random order. Random rows cover the
shape region; the GEOID18 regions extend past the grid. Grid edges, half-cell offsets, region
box edges, poles, the antimeridian and the adjacent representable values form
the edge rows. One percent of rows are null and 0.1% carry NaN or an infinity.
Each measured count is a prefix of the corpus.

## Correctness

At each count, before and after timing, the runner compares the staged and
fused outputs exactly: ordinate bits, statuses, causes and every validity
byte. It also compares both against the PROJ host path
(`cugeo_proj_host_transform_3d`) over the same rows. Statuses, causes and
validity must be equal. Coordinates of OK rows must be finite and within one
micrometre on every axis, degrees counted at the equatorial radius.
Failed rows must be quiet NaN. A mismatch fails the run with exit status 1.

## Timing

Each pair of implementations is timed with CUDA events on one stream, in
alternating order. The default is 20 warmup pairs and 102 sample pairs. A
shared power-of-two repeat count is calibrated until the faster median chunk
reaches 0.1 ms; the run fails if 64 repeats do not reach it. Staged repeats
use one workspace each. Each staged repeat queues one command per launch and
one completion event behind the spin kernel. On the NVIDIA Thor driver
measured, the CUDA launch queue held about 1,000 commands; a larger repeat
blocks the host until the spin ends, and the runner then fails. There are two
boundaries:

- `device-ready`: a spin kernel holds the stream while the host enqueues. The
  events cover device work and device-side launch gaps only. A sample whose
  spin ended before the last enqueue is discarded and retried with a doubled
  spin.
- `enqueue`: the events bracket the host enqueue calls with no spin. Host
  enqueue cost shows wherever it exceeds device time.

The `staged-staged` and `fused-fused` pairs are A/A controls. They set the
noise floor that `analyze.py` applies to the `staged-fused` pair. The
docstring of `analyze.py` states the gain, regression and noise rule.

## Run

Build the library with `--features cuda`. Run from the cugeo-proj directory
through the GPU admission tool:

```text
../cugeo-geometry/tools/gpu_run --exclusive -- uv run python \
  experiments/route-staged-fused/measure.py --library LIBRARY --grids GRIDS \
  --evidence OUT --pairs staged-fused,staged-staged,fused-fused
uv run python experiments/route-staged-fused/analyze.py OUT/run
```

`GRIDS` holds the published PROJ-data files `us_noaa_g2018u0.tif` and
`us_nga_egm96_15.tif` from `cdn.proj.org`. `OUT` must be outside the source
tree. `measure.py` compiles `runner.cu` with the flags of
`config/cuda-build-contract.json` for the device's architecture. It records
the commit, source digests, library, linked PROJ, compiler, kernel resources
from `cuobjdump`, grid and corpus digests, and the GPU state before and after.
`analyze.py` writes `summary.json` and `summary.txt`.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
