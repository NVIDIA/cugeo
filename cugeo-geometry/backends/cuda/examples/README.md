<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct SDK examples

`direct_host.c` uses the installed C11 headers and shared library. It uploads
immutable geometry, evaluates Intersects for seven explicit target pairs, releases
the original inputs/context, and checks the retained nullable result.

`prepared_counts.cpp` uses the header-only C++17 ownership wrapper. Geometry and
nullable group keys are separate inputs; preparing an index copies the keys into
provider-owned state. Output capacity follows the actual distinct nullable group
count. Both examples use the same installed C ABI and GPU provider.

`direct_device.cu` composes a pending producer kernel, GeoArrow device import,
an asynchronous spatial job, and a separate consumer stream. The import waits for
the producer's event, checks device allocation extents, validates offsets, states,
ring encoding and finite XY on the GPU, and copies into SDK-owned storage, so the
caller's buffers may be freed once it returns. The
consumer lease retains result storage after the caller releases its original
result and context references; lease release waits for queued consumer reads.

Device allocations remain caller-owned and immutable while geometry handles or
jobs depend on them. Releasing a descriptor does not protect a caller from an
early `cudaFree`. Jobs retain input handles through completion, copy host target
requests before submission returns, and report per-job status. Last job release
joins its worker; cancellation waits for already submitted work before publishing
a cancelled outcome, and exposes no successful partial result.

Owned-device budgets count the physical VMM allocation granularity, retained
geometry/index/output storage, and each operation's scratch. The host budget
reserves output export capacity plus copied asynchronous target spans. The
global CUDA residency limit is checked at admission; unrelated concurrent CUDA
allocations cannot be constrained by an SDK context. Query
`cugeo_geometry_cuda_context_get_memory_info` for live/peak owned bytes and the global
residency of the latest device free-memory reading. Capability and build metadata remain
`implemented-unqualified` until the separate qualification gates are satisfied.

The installed C/C++ examples build with ordinary host compilers,
`find_package(cugeo_geometry_cuda CONFIG REQUIRED)`, CUDA development headers and the
CUDA driver library. The device example additionally requires NVCC.
No example needs the SQL compiler, Cargo, Python
or an oxide toolchain.
