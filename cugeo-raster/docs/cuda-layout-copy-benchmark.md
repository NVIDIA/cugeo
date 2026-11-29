<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CUDA layout-copy benchmark

`benchmarks/benchmark_layout_cuda.rs` is a correctness-first, conversion-only
benchmark for the explicit CUDA BIP-to-BSQ primitive. It is not a file-read,
decode, metadata, planning, or complete raster pipeline benchmark.

Build and run the exact CUDA artifact on a visible GPU. Keep raw output outside
the repository:

```console
CUDA_HOME=/usr/local/cuda-13.1 CUGEO_RASTER_CUDA_ARCHS=89 \
  cargo bench --locked --features cuda --bench benchmark_layout_cuda -- \
  --width=4096 --height=4096 --bands=3 --warmup=2 --iterations=11 \
  > /tmp/cugeo-raster-layout-cuda.json
```

The generated UInt16 source uses a deterministic analytic bit pattern. Source
and destination have explicit 128-byte-aligned row padding, with padding
sentinels excluded from logical byte accounting. Before emitting any timing,
the benchmark downloads the final output and compares the entire physical
destination, including unchanged padding, with an independently materialized
host BSQ oracle.

The JSON identity packet records the cugeo-raster revision and dirty state, Cargo
lock SHA-256, Rust/CUDA toolchains, GPU model/UUID/driver/compute capability,
compiled SMs, shape, dtype, band count, the exact row pitches and BSQ band
stride, deterministic generator formula, cache policy, uncontrolled power/clock
state, warmup/repetition counts, operation allocation and transfer accounting,
output fingerprints, and every raw sample. It retains three distinct
boundaries:

- native enqueue time from the operation receipt;
- CUDA-event device execution time;
- caller latency from Rust enqueue through event wait.

Source upload, destination initialization, correctness download, host-oracle
construction, and allocation are outside those three timed boundaries. The
operation reports one logical payload of D2D traffic, no H2D/D2H in the timed
operation, and no operation-owned allocation. CUDA allocator owners used by the
harness are reported separately as source/destination physical bytes.

A result is only `measured-correct` evidence for its exact identity packet.
There is no release threshold or historical comparator. Do not describe
conversion-only throughput as end-to-end planar I/O,
codec throughput, zero-copy storage access, or a speedup over an unmeasured
comparator.
