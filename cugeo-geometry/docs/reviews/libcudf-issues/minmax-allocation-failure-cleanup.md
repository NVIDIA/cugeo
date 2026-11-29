<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Minmax allocation-failure cleanup

In libcudf 26.08.00 commit `ff5b362d7c06ae5837fd7a7337e2ae20895f324d`,
fixed-width `minmax_functor::operator()` creates both result scalars with raw
`new` before wrapping them in owners. If construction of the second throws,
the first has no owner to release its device storage.

The [minmax probe](../../../backends/cudf/probes/minmax_failure.cpp)
uses a real limiting output allocator with 256-byte charge alignment and Int64
input `[1,2,3]`. Budgets 0 and 256 reject before the first scalar is allocated;
512 and 768 exercise the failing cleanup path; 1024 permits min=1/max=3. Every process
requires zero requested bytes, charged bytes and allocations after retirement,
including allocation failures. These are allocator counters, not physical GPU
residency. The probe does not change the current resource.

libcudf 26.10.00 makes the immediate-ownership correction (rapidsai/cudf#23752,
commit `da11548160`). The stock 26.08.01 package retains the limitation, and
`cugeo_geometry_cudf_libcudf_defect_minmax-allocation-failure` shows it on a linked
libcudf below 26.10.00 with the same budgets; the
[backend README](../../../backends/cudf/README.md#stock-and-patched-libcudf)
names the production minmax callers.
