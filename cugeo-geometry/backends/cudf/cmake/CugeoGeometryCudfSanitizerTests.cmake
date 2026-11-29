# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ComputeSanitizer.cmake must define the sanitizer commands before this file is included.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/KnnAverageSanitizerTests.cmake")

# libcudf's default pinned resource holds its RMM pool through a raw pointer
# it never deletes and offers no call that releases it. Full leak checks use
# zero pool sizes from _cugeo_geometry_cudf_add_entry unless DEFAULT_PINNED_POOL
# preserves the pool for the getter or a configured construction check. These
# entries use cudf_pinned_pool_memcheck.py --expect-pool-leak to admit only the
# documented reservation and fail on any other finding. When cuDF owns/releases
# the pool, the getter and configured checks run clean and fail their removal
# expectations; remove their allowances and the helper's zero pool sizes then.
set(CUGEO_GEOMETRY_CUDF_PINNED_POOL_MEMCHECK_COMMAND
  "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cudf_pinned_pool_memcheck.py")
include("${CMAKE_CURRENT_LIST_DIR}/CugeoGeometryCudfSourcePublicationCases.cmake")
# libcudf defects, checked against the libcudf this tree links: those the
# cugeo-geometry-velox cuDF patch series works around
# (backends/velox/patches/README.md), the copy-bitmask defect for
# which some initcheck entries disable Host API checks and selected entries
# keep full checks with named external-defect classifications, and
# contiguous-split, which observes metadata and opaque packed-buffer
# copies with precisely attributed provider split-sizing companions. A
# companion alone cannot establish that copy defect's presence or absence.
# Also minmax-allocation-failure, which libcudf 26.10.00 fixes. Each entry passes
# while libcudf matches its expectation. A defect is expected fixed when the
# linked libcudf's version is at or above the upstream fix version recorded in
# CUGEO_GEOMETRY_CUDF_LIBCUDF_DEFECT_FIX_VERSIONS, or when
# CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS names it (set it to all of them for a
# libcudf built with those patches); otherwise it is expected present, which
# includes every defect with no recorded fix version. An entry that fails with
# "libcudf no longer shows" signals removal of its patch or exception once
# the libcudf floor includes the fix. For copy-bitmask, remove the
# copy-bitmask-padding declarations and restore Host API checks in
# entries that disable them.
set(CUGEO_GEOMETRY_CUDF_LIBCUDF_DEFECT_FIX_VERSIONS
  "minmax-allocation-failure=26.10.00")
set(CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS "" CACHE STRING
  "libcudf defects the linked libcudf fixes beyond those its version fixes (arrow-slice-bounds;copy-bitmask;to-arrow-host-null-payload;parquet-page-count-scan;parquet-page-descriptor;concatenate-null-payload;scalar-replace-null-payload;minmax-allocation-failure;contiguous-split)")

set(CUGEO_GEOMETRY_CUDF_COPY_BITMASK_SIGNATURES
    [=[^========= Host API memory access error at host access to 0x[0-9a-fA-F]+ of size 64 bytes$]=]
    [=[^=========     Uninitialized access to 0x[0-9a-fA-F]+ on access by cudaMemcpy source$]=]
    [=[^=========     Saved host backtrace up to driver entry point at error$]=]
    [=[^=========         Host Frame: cudaMemcpyBatchAsync \[0x[0-9a-fA-F]+\] in librmm\.so$]=]
    [=[^=========         Host Frame: rmm::_RMM_26_10::detail::memcpy_async\(void\*, void const\*, unsigned long, cuda::__4::stream_ref\) \[0x[0-9a-fA-F]+\] in librmm\.so$]=]
    [=[^=========         Host Frame: rmm::_RMM_26_10::device_buffer::copy_async\(void const\*, unsigned long\) \[0x[0-9a-fA-F]+\] in librmm\.so$]=]
    [=[^=========         Host Frame: rmm::_RMM_26_10::device_buffer::device_buffer\(void const\*, unsigned long, unsigned long, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>\) \[0x[0-9a-fA-F]+\] in librmm\.so$]=]
    [=[^=========         Host Frame: rmm::_RMM_26_10::device_buffer::device_buffer\(void const\*, unsigned long, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::any_resource<cuda::mr::__4::device_accessible>\) \[0x[0-9a-fA-F]+\] in librmm\.so$]=]
    [=[^=========         Host Frame: cudf::detail::copy_bitmask\(unsigned int const\*, int, int, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>\) \[0x[0-9a-fA-F]+\] in libcudf\.so$]=]
    [=[^=========         Host Frame: cudf::detail::copy_bitmask\(cudf::column_view const&, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>\) \[0x[0-9a-fA-F]+\] in libcudf\.so$]=]
    [=[^=========         Host Frame: cudf::column::column\(cudf::column_view, cuda::__4::stream_ref, cuda::mr::__4::__version_bump_ver4_::resource_ref<cuda::mr::__4::device_accessible>\) \[0x[0-9a-fA-F]+\] in libcudf\.so$]=]
)

cugeo_geometry_cudf_include_registrations(sanitizer)
