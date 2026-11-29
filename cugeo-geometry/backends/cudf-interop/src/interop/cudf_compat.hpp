// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the spelling of the libcudf calls whose resource parameters differ
// across the supported libcudf range (stock 26.08 to 26.x, and cuGeo's
// patched closure).
// Does not own: which resources callers pass, or any other libcudf call.
//
// Where libcudf has no overload that takes a separate temporary resource,
// libcudf allocates those temporaries from
// ::cudf::get_current_device_resource_ref() and `temporary` is unused:
// - batch_null_count takes one only in cuGeo's patched libcudf; CMake
//   detects the declaration (cmake/CudfApi.cmake) and records it in the
//   installed package, because it decides which symbol the archive links;
// - gather takes ::cudf::memory_resources from libcudf 26.10.
#pragma once
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/version_config.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>
#include <memory>
#include <vector>

#if CUDF_VERSION_MAJOR != 26 || CUDF_VERSION_MINOR < 8
#error "cudf-interop supports libcudf 26.08 to 26.x"
#endif
#if !defined(CUGEO_GEOMETRY_CUDF_INTEROP_NULL_COUNT_RESOURCE)
#error "CUGEO_GEOMETRY_CUDF_INTEROP_NULL_COUNT_RESOURCE must be defined by the build"
#endif
#if CUDF_VERSION_MINOR >= 10
#define CUGEO_GEOMETRY_CUDF_INTEROP_GATHER_RESOURCES 1
#else
#define CUGEO_GEOMETRY_CUDF_INTEROP_GATHER_RESOURCES 0
#endif

namespace cugeo::geometry::cudf_interop::detail {
template <class Resource>
constexpr bool null_count_takes_resource =
    requires(::cudf::host_span<::cudf::bitmask_type const* const> masks, ::cuda::stream_ref stream, Resource r) {
      ::cudf::batch_null_count(masks, 0, 0, stream, r);
    };
static_assert(null_count_takes_resource<rmm::device_async_resource_ref> == bool(CUGEO_GEOMETRY_CUDF_INTEROP_NULL_COUNT_RESOURCE),
    "cmake/CudfApi.cmake and the compiler disagree on the batch_null_count overload set");
inline std::vector<::cudf::size_type> batch_null_count(::cudf::host_span<::cudf::bitmask_type const* const> masks,
    ::cudf::size_type start, ::cudf::size_type stop, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref temporary) {
#if CUGEO_GEOMETRY_CUDF_INTEROP_NULL_COUNT_RESOURCE
  return ::cudf::batch_null_count(masks, start, stop, stream, temporary);
#else
  (void)temporary;
  return ::cudf::batch_null_count(masks, start, stop, stream);
#endif
}
inline std::unique_ptr<::cudf::table> gather(::cudf::table_view const& source,
    ::cudf::column_view const& map, ::cudf::out_of_bounds_policy bounds, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref output, rmm::device_async_resource_ref temporary) {
#if CUGEO_GEOMETRY_CUDF_INTEROP_GATHER_RESOURCES
  return ::cudf::gather(source, map, bounds, stream, ::cudf::memory_resources{output, temporary});
#else
  (void)temporary;
  return ::cudf::gather(source, map, bounds, stream, output);
#endif
}
} // namespace cugeo::geometry::cudf_interop::detail
