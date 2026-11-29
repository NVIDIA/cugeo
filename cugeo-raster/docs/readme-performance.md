<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Affine compute measurement record

This record identifies one affine sampling compute measurement on a local
development machine. It is not a portable performance promise or an end-to-end
raster workflow measurement.

## Result

Measurements were captured on 2026-09-20. Each summary combines two complete
runs. Every run contains two groups of 30 recorded samples after five excluded
warmups, for 120 CPU and 120 GPU samples per row.

| Output | CPU median | CPU p10–p90 | GPU median | GPU p10–p90 | CPU / GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512² | 2.229364 ms | 2.160362–2.256334 ms | 0.015360 ms | 0.015261–0.015974 ms | 145.14× |
| 2048² | 35.736124 ms | 35.088345–39.208258 ms | 0.159472 ms | 0.158720–0.159744 ms | 224.09× |
| 4096² | 143.861365 ms | 141.718262–160.876594 ms | 0.631808 ms | 0.630784–0.632832 ms | 227.70× |

The two per-run medians were:

| Output | CPU runs | GPU runs |
| --- | --- | --- |
| 512² | 2.240015, 2.166654 ms | 0.015360, 0.015360 ms |
| 2048² | 35.904728, 35.625743 ms | 0.159536, 0.158912 ms |
| 4096² | 144.413839, 143.024801 ms | 0.630784, 0.632672 ms |

## Matched workload

- operation: cugeo-raster affine sampling;
- source and destination: generated packed-BIP UInt16, three bands;
- output sizes: 512², 2048², and 4096²;
- source recipe: `(row_major_logical_index * 17 + 23) % 65521`;
- destination-to-source transform: `(0.375, 1, 0, 0.375, 0, 1)` in native
  coefficient order;
- interpolation: nearest;
- outputs: pixels, one status byte per pixel, and packed validity;
- plans and caller source/destination buffers: reused;
- correctness: exact pixels, status, validity, padding, and unused validity
  bits on the GPU packet; exact pixels, status, and validity on the host run;
  and
- fallback and layout conversion: none.

The CPU route was `host-generic-strided` through the public native affine plan.
Its receipt reported one operation allocation. The GPU route was the
`cuda-u16-bip-pixel-double` specialization on an explicit non-default stream;
it used two launches and reported zero operation allocations.

## Timing boundary

CPU time is `ComputeReceipt.execution_time_ns` around native sampling, status,
and validity work. GPU time is the same-caller-stream CUDA event interval around
the public enqueue, containing both shipping kernels and any device-idle gap
between the start event and first kernel. The ratio is therefore a compute-stage
comparison of the current host and CUDA implementations.

Allocation/setup, plan construction, initial H2D source population, validation
D2H copies, and file I/O are outside both timed boundaries. There are no H2D,
D2H, or D2D transfers inside the measured operation. This table does not
measure decoding, cugeo-proj coordinate operations, RPC/DEM geometry, complete
orthorectification, or transferring a result back to the host.

## Machine and build identity

- repository revision: `6c9eb567bd6c86b438cbbffee951423eb70fc52c`;
- Cargo lock SHA-256:
  `69b23e647b58d07ff141f9f3f923c29d82dd23be8de3eaaf8da51c2d56198dc2`;
- host: Linux 6.11, x86-64, Intel Core i9-14900K, 32 logical CPUs;
- GPU: NVIDIA RTX 6000 Ada Generation,
  UUID `GPU-2bf97bed-11b7-51da-2c17-94e1946f5b06`, compute capability 8.9;
- driver: 580.126.16; CUDA runtime 13.1; compiled target `sm_89`;
- host build: release, no optional features;
- GPU build: release, `cuda` feature;
- Rust 1.85.1; Python 3.12.3; NumPy 2.5.3; and
- generated-source implementation:
  `benchmarks/benchmark_affine_stages.cu`, SHA-256
  `6825edc7efd1b33a62854efd611c3855dfee540fe8e56db93897aa4ae6c37d23`.

The implementation source matched the named revision. The working tree also
contained documentation-only README/SVG work and a pre-existing `AGENTS.md`
change; none participates in the built raster implementation.

## Limitations

Power and clocks were not locked. A separate process retained 602 MiB on the
GPU after capture, although observed GPU utilization was 0% at that check; the
repeat medians above show the measured stability but do not prove a quiescent
system. The CPU and GPU implementations have different allocation behavior as
reported above. Results should not be generalized to other raster shapes,
dtypes, layouts, interpolation modes, hardware, transfers, codecs, or complete
pipelines.

The GPU side uses the existing AF1 protocol documented in
[the affine CUDA performance baseline](affine-performance-baseline.md). The
raw machine-local packets were written under `/tmp` and are intentionally not
treated as release evidence.
