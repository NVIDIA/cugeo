<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Pinned-host pool lifetime

In libcudf 26.08.00 commit `ff5b362d7c06ae5837fd7a7337e2ae20895f324d`,
`cpp/src/utilities/host_memory.cpp` retains the default pinned-host pool through
a raw pointer with no destructor. Its initial reservation is 0.5% of device
memory, capped at 64 MiB, and its default maximum is sixteen times the initial
size. A sanitizer can report the reservation at process exit. This is pinned
host memory with a process lifetime, distinct from leaked per-query device
allocations; it does not establish repeated per-query growth.

`LIBCUDF_PINNED_POOL_SIZE=0` and `LIBCUDF_PINNED_POOL_MAX_SIZE=0` disable this
pool for a diagnostic process; a zero maximum routes allocations directly to
the upstream pinned resource. Such a run does not qualify the default pool
configuration. Embedded code must preserve the application's process-wide
resource choices. The backend's
[host-allocation contract](../../../backends/cudf/README.md#host-engines-that-own-device-and-pinned-host-memory)
describes its host allocator integration.

No pool-lifetime patch or upstream removal criterion is recorded in the
[patch inventory](../../../backends/cudf/patches/README.md).

libcudf and RMM offer no call that releases this pool:
`cudf::set_pinned_memory_resource` replaces the resource and leaves the pool
allocated. Every backend ctest that runs memcheck with `--leak-check full` runs
with both sizes 0, and one entry keeps the default pool to show that the
linked libcudf still leaks it. The
[cugeo-geometry-cudf README](../../../backends/cudf/README.md#stock-and-patched-libcudf)
lists this pool with the backend's other stock libcudf defects, and
[CugeoGeometryCudfSanitizerTests.cmake](../../../backends/cudf/cmake/CugeoGeometryCudfSanitizerTests.cmake)
gives that entry's removal condition.
