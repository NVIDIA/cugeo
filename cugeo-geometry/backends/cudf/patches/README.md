<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# libcudf patches

The stock 26.10.02 build from `tools/build_native.sh` applies none of these
patches. `CUGEO_GEOMETRY_CUDF_STOCK_CUDF=ON` rejects a manifest with applied patches.
Stock libcudf's mask-padding limitation is described in the
[backend README](../README.md#stock-and-patched-libcudf).

Most patches here route libcudf temporaries through explicit resources.
`cccl-3.6-nvcc13-bool-constant` fixes a libcudf build defect until the libcudf
cuGeo builds against contains the upstream fix. A libcudf defect that only a
sanitizer reports is excluded instead, and
[Retired patches](#retired-patches) lists the patches that were removed.

For an optional source-built closure, the dependency manifest records an ordered
patch list. Configuration resolves each ID through [patch-ids.json](patch-ids.json)
and requires the recorded SHA-256 to match a file under that ID; it never reads
the recorded patch path. Merely retaining a file here does not select it.
[Source inventory](../../../tools/native/source_inventory.py) and
[VerifyNativeDependencies.cmake](../cmake/VerifyNativeDependencies.cmake) enforce
this check. Configuration verifies an installed closure; it does not apply patches.

The [patched libcudf build](build-patched-libcudf.md) applies seven 26.12 patches,
in table order from Arrow BOOL through row preprocessing, to cuDF commit
`b181934555d271dc59cc783417c30a633dfcebbe`. The equality and nullable-logic
patches form a separate composition; nullable logic applies after equality.
That page owns the build prerequisites.
The backend selects strict temporary routing only when the manifest contains
all six `CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS` in [CMakeLists.txt](../CMakeLists.txt).

## Defects and removal conditions

The conditions below describe what a replacement dependency must provide.
Except where a row names one, no public upstream issue or fixed release is
recorded for these patches.
A condition is not evidence that an upstream release meets it.
Each `cugeo_geometry_cudf_libcudf_defect_*` ctest expects its defect fixed when the
configured libcudf version is at or above the upstream fix version listed in
`CUGEO_GEOMETRY_CUDF_LIBCUDF_DEFECT_FIX_VERSIONS`
([CugeoGeometryCudfSanitizerTests.cmake](../cmake/CugeoGeometryCudfSanitizerTests.cmake)),
or when `CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS` names it for a patched libcudf;
a defect with no recorded fix version is expected present otherwise. Resource-routing
changes cover the named paths; they do not by themselves establish query-wide
memory limits or concurrent execution qualification.

### libcudf 26.12

| Patch | Upstream defect or limitation | Removal condition |
| --- | --- | --- |
| [arrow-bool-explicit-temporary-resource](cudf-26.12-arrow-bool-explicit-temporary-resource.patch) | Arrow BOOL packing implicitly selects the current temporary resource. | `bools_to_mask` passes the explicit export resource for both output and temporary allocations. |
| [cccl-3.6-nvcc13-bool-constant](cudf-26.12-cccl-3.6-nvcc13-bool-constant.patch) | nvcc 13.1 and 13.2 rewrite `std::bool_constant<true>` in `dispatch_bool` into an expression naming a private type, so libcudf does not compile. Fixed in cuDF by rapidsai/cudf#24290 (`6142c7963d`), which the pinned commit predates. The [patched libcudf build](build-patched-libcudf.md) and `backends/velox/tools/build-cudf.sh` apply it. | The pinned cuDF commit contains rapidsai/cudf#24290. |
| [streaming-explicit-resources](cudf-26.12-streaming-explicit-resources.patch) | Streaming groupby loses its cached descriptor owner and uses current-resource state and scratch. | The factory owner and explicit resource survive all covered streaming operations. |
| [streaming-gather-explicit-temporary](cudf-26.12-streaming-gather-explicit-temporary.patch) | Streaming key compaction implicitly selects the current temporary resource. | Its gather passes `memory_resources{temp_mr, temp_mr}` or an equivalent explicit bundle. |
| [concatenate-explicit-resources](cudf-26.12-concatenate-explicit-resources.patch) | Concatenation uses current-resource descriptors, counters and scratch. | The output and temporary resources propagate through concatenate and mask construction. |
| [q5-partition-sort-explicit-resources](cudf-26.12-q5-partition-sort-explicit-resources.patch) | Partition and multi-key sort use current-resource scratch; streaming join has no checked output cap. | Equivalent explicit-resource entry points and a join cap reject excess matches before result-map allocation. |
| [row-preprocessing-explicit-resources](cudf-26.12-row-preprocessing-explicit-resources.patch) | Row preprocessing, struct null propagation and streaming finalization use current-resource allocations. | Output and temporary resources propagate through sanitation, mask combination, gathers and finalization. |
| [binary-equality-explicit-resources](cudf-26.12-binary-equality-explicit-resources.patch) | Fixed-width equality device views and scratch use the current resource. Its added asynchronous mask helper has an unsafe host-source lifetime. | Equality values use explicit resources; the unused helper is removed or retains host metadata through the device read. |
| [nullable-logic-explicit-resources](cudf-26.12-nullable-logic-explicit-resources.patch) | Owning cuDF columns require an exact null count; nullable Boolean logic needs independent data and validity ownership. | Equivalent asynchronous NOT/AND/OR support keeps validity separate, with explicit streams and resources. |

## Retired patches

A patch is retired once the supported libcudf (the floor, or the pinned
commit for the closure) contains its fix, or when it only changes
what a sanitizer reports or how libcudf is built, which cuGeo handles outside
libcudf. Stock libcudf 26.10.02 is the floor and the build the tests run on.

| Retired patch | Why | Replacement |
| --- | --- | --- |
| `configurable-install-rpath` (26.12) | A build-only patch: libcudf's CMake sets `INSTALL_RPATH` to `$ORIGIN` whatever the caller passes. | [`set_libcudf_rpath.cmake`](../tools/set_libcudf_rpath.cmake) sets the installed library's run path after `cmake --install`; the [patched libcudf build](build-patched-libcudf.md) and `build-cudf.sh` run it. |
| `streaming-view-owner`, `minmax-scalar-owners`, `descriptor-minmax-resources`, `named-descriptor-minmax-resources`, `streaming-explicit-resources`, `gather-concatenate-resources`, `filter-resources` and `arrow-bool-explicit-temporary-resource` (26.08.00) | Patches to libcudf 26.08.00, below the 26.10.02 floor. `minmax-scalar-owners` fixed `cudf::minmax` leaking its first result scalar when the second allocation fails; libcudf 26.10.00 contains that fix (rapidsai/cudf#23752, `da11548160`). | None for the 26.08.00 routing patches. The 26.12 patches above cover the streaming, concatenate and Arrow BOOL paths. `cugeo_geometry_cudf_libcudf_defect_minmax-allocation-failure` expects the minmax defect fixed from 26.10.00 (`CUGEO_GEOMETRY_CUDF_LIBCUDF_DEFECT_FIX_VERSIONS`). |
| `copy-bitmask-padding` (26.08.00) | Sanitizer only: `copy_bitmask` copies mask padding that no kernel writes; the logical bits are correct. | None. `cugeo_geometry_cudf_live_stage_selected_derive_test_initcheck`, `cugeo_geometry_cudf_live_result_stream_test_initcheck`, `cugeo_geometry_cudf_live_stage_calendar_test_initcheck` and `cugeo_geometry_cudf_live_stage_join_qual_order_initcheck`, whose result columns `copy_bitmask` copies, run with Host API checks off until `cugeo_geometry_cudf_libcudf_defect_copy-bitmask` fails with "libcudf no longer shows". |
| `concatenate-initcheck-initialization` (26.12) | Sanitizer only: `fused_concatenate_kernel` reads the payload under NULL rows, which cuDF leaves unspecified. `cugeo_geometry_cudf_libcudf_defect_concatenate-null-payload` reproduces the reports on stock 26.08.01; the same kernel reads the payload in the 26.10.00 and main sources. Not filed upstream. | None. A kernel-name exclusion loses the kernel's writes, so initcheck then reports every later read of the concatenated column as uninitialized: excluding the kernel in `cugeo_geometry_cudf_live_stage_exact_numeric_text_initcheck` produced 468 such reports from libcudf's merge-sort comparator. No cuGeo sanitizer ctest reaches the defect on stock 26.08.01. |
| `valid-if-active-thread-guard` and `gather-device-view-reference` (26.12) | Diagnostic candidates for gather's validity kernel. Stock 26.08.01 reports nothing from that path: `cugeo_geometry_cudf_libcudf_gather_nullable_initcheck` and `_memcheck` run a nullable gather clean. | None. |

## Defect contracts

The [libcudf defect contracts](../../../docs/reviews/libcudf-issues/README.md)
link ownership and padding probes, describe the process-lifetime pinned-host
pool, and state the Arrow BOOL and equality integration constraints. Build and
sanitizer results depend on the selected dependency bytes and tool versions;
this inventory makes no qualification claim.

For CUDA 13 batch-copy paths, use Compute Sanitizer 2026.3 or later for
initcheck: NVIDIA's [release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html#updates-in-2026-3)
identify that release as adding `cudaMemcpyBatchAsync` support. The backend's
sanitizer registrations in [CMakeLists.txt](../CMakeLists.txt) and
[CugeoGeometryCudfSanitizerTests.cmake](../cmake/CugeoGeometryCudfSanitizerTests.cmake)
enforce the minimum where required. A diagnostic patch is not a substitute for supported
sanitizer tooling.
