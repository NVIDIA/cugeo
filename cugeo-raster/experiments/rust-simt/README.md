<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust SIMT experiment

This standalone R1 crate reuses cugeo-proj's exact cuda-oxide stack: commit
`6abfaa091e29a6275c1943895bfbc97efa306e98`, cargo-oxide 0.2.1,
`nightly-2026-08-28`, cuda-core 0.3.1, and libm 0.2.15. It is absent from the
normal workspace, build, and wheel.

The experiment has positive-stride multiband UInt16 nearest and bilinear affine samplers
with the v1 pixel-center convention, strict contributing-neighbor
bounds/validity, any-band nodata, all-band fill, status, exact-edge handling,
and ties-to-even conversion. A separate kernel packs pixel status into the
Arrow-compatible destination-validity bitmap while preserving unused high
bits. Both sampling functions are device-callable from their bulk kernels. The
runtime harness compares both against the cugeo-raster host core and deliberately
uses a non-default CUDA stream.

```console
CUGEO_RASTER_CARGO_OXIDE=/path/to/cargo-oxide experiments/rust-simt/run.sh
CUGEO_RASTER_CARGO_OXIDE=/path/to/cargo-oxide experiments/rust-simt/run.sh --run
```

The harness uses padded source and destination row/pixel layouts, so generated
addressing is no longer limited to packed buffers. Compilation can be qualified
without a GPU. Nearest/bilinear pixel, status, and validity agreement passes on
an RTX 6000 Ada using the non-default-stream harness. Performance, sanitizer,
artifact ABI, and packaging remain open before any promotion decision.
