<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Validity-mask copy padding

In libcudf 26.08.00 commit `ff5b362d7c06ae5837fd7a7337e2ae20895f324d`,
`detail::copy_bitmask` copies the padded allocation size for a zero-offset
mask. Gather need only initialize the words that contain logical row bits.
Copying a gathered mask can therefore read uninitialized trailing bytes even
when all logical values and validity bits are correct.

The [isolated reproducer](../../../backends/cudf/probes/validity_copy.cpp)
compares direct copy, gather then copy, and gather followed by initialization
of only the trailing mask bytes. For input `[11, NULL, 33]`, reverse gather
must return `[33, NULL, 11]` in both gathered cases. Initializing padding must
leave every logical bit and value unchanged. This distinguishes padding reads
from result corruption.

The [boundary probe](../../../backends/cudf/probes/mask_copy_boundaries.cpp)
checks offsets and multiword lengths, round-trip logical bits, source guards,
destination padding, allocation-failure retirement and invalid inputs.
The patch that corrected this (read only logical source words, initialize
destination padding, for zero-offset and offset copies) is retired: the
[patch inventory](../../../backends/cudf/patches/README.md#retired-patches)
names the initcheck ctests that keep Host API checks off in its place, and
`cugeo_geometry_cudf_libcudf_defect_copy-bitmask` reproduces the padding read on the
linked libcudf. Stock 26.08.01 retains the padding limitation. Padding
checks do not establish general resource routing or pinned-host pool lifetime.
