<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CUDA Tile experiment

This directory is the optional T1 compute experiment. It is not imported by
the `cugeo.raster` package and does not change the CUDA 13.1 portable build floor.

`affine_nearest.py` and `affine_bilinear.py` express deliberately narrow packed
interleaved UInt16 kernels with three bands in the supplied AOT signatures.
They cover nearest and bilinear affine sampling, Arrow-compatible source and
destination validity, strict all-band nodata, output fill, edge-safe partial
tiles, v1 pixel status codes, and ties-to-even UInt16 conversion. Unused high
bits in the final destination-validity byte are preserved.

`layout.py` adds a regular packed UInt16, three-band interleaved-to-planar
conversion. It isolates layout traffic from coordinate and sampling work and
handles partial final tiles.

The bring-up version is cuTile Python 1.6.0 with TileIR 13.4.59. Generate an
architecture-independent test artifact without initializing a CUDA device:

```console
.venv/bin/python experiments/cutile/compile_tileir.py /tmp/cugeo_raster.tileir
.venv/bin/python experiments/cutile/compile_tileir.py \
  --kernel bilinear /tmp/cugeo-raster-bilinear.tileir
.venv/bin/python experiments/cutile/compile_tileir.py \
  --kernel layout /tmp/cugeo-raster-layout.tileir
.venv/bin/python experiments/cutile/compile_tileir.py \
  --format cubin --gpu-code sm_80 /tmp/cugeo-raster-sm80.cubin
```

Do not check generated TileIR or cubins into the repository until the runtime
ABI, redistribution, target architectures, and cache policy are qualified.
The compile helper defaults `CUDA_TILE_CACHE_DIR` to
`/tmp/cugeo-raster-cutile-cache`; set it explicitly when measuring cache behavior.
`experiments/cutile/run_compile.sh` regenerates all three kernels as portable
TileIR and as sm_80/sm_90 cubins in a temporary directory.
`experiments/cutile/run_runtime.sh` uses CUDA Runtime API allocations exposed
through the CUDA Array Interface and runs all three kernels on a non-default
stream. It
checks layout conversion, nearest validity/nodata/fill/status, and fractional
bilinear output against CPU references. Pass `--benchmark-size 2048
--iterations 30` for warmed CUDA-event timing of nearest and bilinear C3 UInt16
identity workloads with source/destination validity enabled. AOT loading
remains GPU-required acceptance work. The native CUDA Tile C++ route separately needs
CUDA Toolkit 13.3 or newer, C++20, `--enable-tile`, and `sm_80` or newer.
