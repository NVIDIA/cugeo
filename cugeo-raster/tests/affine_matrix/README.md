<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Shared affine reference matrix

`mod affine_matrix;` gives an affine candidate test the ordered
`REFERENCE_CASES`, deterministic source construction, canonical result
fingerprinting, and CUDA lifecycle descriptors. The Rust host sampler is the
baseline for pixel status and validity. Bilinear physical-edge values and
coverage are independently pinned to GDAL 3.8.4 in
`../data/bilinear_edges.json`. Candidate code must not edit a case or derive a
separate expected result. `scripts/generate_bilinear_edges.py` regenerates the
matrix fingerprints affected by edge and invalid-neighbor normalization using an independent
input-weight model.

The fingerprint is FNV-1a over a version tag, dtype, band count, logical native
output bits, the complete destination-validity bytes, and pixel-status bytes.
It excludes timing, route choice, and physical padding. Tests independently
require padding sentinels and source bytes to remain unchanged. Unused high
bits in the final validity byte are therefore part of the frozen result.

The lifecycle list is descriptive until run by a CUDA-visible runtime harness.
Entries marked `requires_gpu_runtime` are not evidence that a GPU test ran.
Compile-only CUDA rails only prove that candidate consumers still build.
