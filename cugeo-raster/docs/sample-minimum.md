<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Four-scene CUDA sample-to-minimum

`SampleMinimumSpec` is the one production fusion leaf selected by the Stage E
review. Its contract is intentionally closed:

- exactly four sources;
- CUDA-device UInt16, three bands, tight or pitched BIP;
- one affine transform per source and nearest or bilinear sampling;
- zero fill, no source validity, nodata, coordinate map, radiometry, or band
  interpretation;
- one caller-owned UInt16/C3 BIP destination and one byte of status per output
  pixel;
- one current CUDA context and one selected CUDA stream, including defaults.

The native implementation submits four ordered kernels. Each kernel samples
one source directly into registers and updates the selected minimum, so no
candidate raster, coordinate raster, scratch allocation, layout conversion,
or transfer is created. A pixel with no in-bounds scene is zero-filled and
reports `OutsideSource`; otherwise it reports `Valid`. Destination row padding
is preserved.

Rust exposes `SampleMinimumSpec -> SampleMinimumPrepared ->
SampleMinimumExecution -> SampleMinimumReceipt`. The C ABI provides the same
prepared/execution lifecycle with retained foreign-owner callbacks; C++ wraps
it with move-only owners. Python exposes the names under `cugeo.raster.cuda` and
retains the four input arrays, destination, status array, stream owner, and
prepared owner until close.

Read-only sources may share storage. The caller guarantees disjoint writable
samples and no output/input or output/output overlap; no runtime alias proof
is performed. Positive aligned strides, extents, context and lifetime checks
remain required.

The receipt reports four launches, every active addressed source/output/status
byte, zero intermediate/scratch/operation allocation, zero transfer bytes, and
`fallback=false`. Unsupported semantics fail before submission. The modular
affine plus temporal-reducer pipeline remains the product default and is the
only route for other scene counts, types, layouts, masks, nodata, fill, or
reducers; cugeo-raster does not silently route an unsupported fused request to it.

The approved-GPU rail runs `tests/sample_minimum_cuda_runtime.rs`, which checks
full pixels, status, padding preservation, memory facts, and lifecycle. The
8192-square performance cell remains a benchmark regression rather than a
portable latency promise.
