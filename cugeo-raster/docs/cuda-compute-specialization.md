<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CUDA compute specialization contract

cugeo-raster binds compute dispatch from the validated, authoritative source and
destination strides. It does not relabel, convert, copy, or fall back to make a
view eligible. A receipt whose name contains `specialized` therefore identifies
a distinct native memory-access path, not merely a recognized layout.

## Current dispatch

| Operation | Validated source | Receipt route | Executing backend/path |
| --- | --- | --- | --- |
| affine, CRS reprojection, or orthorect sampling | tight or pitched BIP | `bip-direct` | `cuda-pitched-bip-specialized`; typed row pointer plus interleaved pixel/band indexing |
| eligible exact identity affine | eligible packed view | `identity-copy` | `cuda-memcpy2d` |
| restricted UInt16 C3/C4 nearest affine | pitched BIP, zero fill/origin, no source validity/nodata or coordinate map | `bip-direct` | `cuda-u16-bip-pixel-double`; one output pixel per thread with binary64 coordinates |
| exact quarter-pixel UInt16 C3/C4 affine, width at most 8192 | same restricted pitched-BIP domain | `bip-direct` | `cuda-u16-bip-quarter-float`; binary32 coordinates plus a separate status-to-validity pack |
| affine-family sampling | single-band, BIL, BSQ, or general positive strides | `generic-direct` | `cuda-generic-strided`; authoritative row/pixel/band byte strides |
| composite accumulation/medoid | tight or pitched BIP C3/C4, or first-valid C8 | `cuda-recognized-bip-specialized` | fixed-band typed row/pixel indexing |
| composite finalization | tight or pitched BIP C3/C4 | `cuda-recognized-bip-specialized` | fixed-band typed row/pixel indexing |
| other valid composite views and unsupported band/reducer combinations | recognized generic route | corresponding generic byte-stride accessor |

Affine-family BIP kernels support UInt8, UInt16, and Float32, nearest or
bilinear interpolation, arbitrary nonzero band counts, optional validity and
status output, nodata, and row pitch. Each thread owns one byte of output
validity and processes up to eight destination pixels; no two threads own the
same pixel. Composite keeps the same eight-pixels-per-thread ownership and
reducer semantics. Both paths preserve destination padding and source storage.

Published composite enum values for CUDA single-band and BSQ specialization
remain reserved for ABI compatibility, but current dispatch never emits them.
Those layouts execute directly through the generic stride path. Pitched BSQ is
not converted to BIP and is not labelled specialized; a distinct BSQ kernel
requires matched correctness and performance evidence before it can be added.

All CUDA entry points retain caller-owned buffers through device completion,
receive an explicit resolved stream and current CUDA context, enqueue no
host fallback, and introduce no operation-owned allocation or transfer. Mask,
nodata, status, coordinate-failure, interpolation, fill, and tie behavior are
unchanged from the generic oracle.

The reviewed dispatch predicate is intentionally literal. The native
restricted predicate requires the authoritative public `bip-direct` route and
C3 or C4 physical strides. Every C1 view remains `generic-direct`: with one
band, BIP, BIL, and BSQ are physically indistinguishable, so the public layout
classifier deliberately does not invent an interleave. The native predicate
mirrors that decision and cannot enqueue an unreachable C1 specialization.
The quarter-float leaf requires the exact
`[0.25, 1, 0, 0.25, 0, 1]` transform and source and
destination widths no greater than 8192. Other nearest transforms in the same
restricted UInt16 domain use the one-pixel binary64 leaf. Masks, nodata,
nonzero fill/origin, coordinate maps, other types/band counts, and every other
layout remain on the semantic-complete kernel. The optional NPP comparator is
not selected by the status-producing affine API: its qualified domain has no
status consumer and fully interior footprints, so making it automatic here
would weaken the public pixel contract.

## Focused evidence harness

Run the matched affine and composite comparison on an otherwise idle GPU:

```bash
CUDA_HOME=/usr/local/cuda-13.1 \
CUDACXX=/usr/local/cuda-13.1/bin/nvcc \
CUGEO_RASTER_CUDA_ARCH=89 \
benchmarks/run_compute_specialization.sh
```

The affine executable alternates the generic and BIP-specialized kernels over
the same awkward 1001 x 997 UInt16/C3 pitched source and identical transform.
The ignored Rust test compares composite first-valid Float32/C8 accumulation
over the same pitched allocation. Both use CUDA-event payload timing after
warm-up, exclude allocation and host transfers, and require byte-exact output,
validity, status, count, and padding equality before reporting raw samples.
The affine harness also submits a malformed specialized stride declaration and
requires typed rejection with null execution state and untouched output.
Output records the revision, Cargo.lock hash, tree state, GPU/runtime identity,
compiled SM, pitches, protocol, and hashes. An observed ratio is not a portable
performance claim; only a clean-tip, quiescent, repeated matched run can support
one.

The full 64-through-4096 stage-separated protocol, typed evidence packet, and
representative Nsight capture commands are documented in
[Affine CUDA performance baseline](affine-performance-baseline.md). That AF1
protocol supersedes aggregate benchmark wall time for optimization selection.
