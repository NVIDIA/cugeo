// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_arrow_interop.hpp"

#include "api_boundary.hpp"

#include <cudf/interop.hpp>
#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <iterator>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

cugeo_geometry_cudf_status to_schema(::cudf::table_view const& view,
                       std::span<NativeArrowColumnSchema const> columns,
                       NativeArrowSchemaRoot* output) noexcept
{
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  *output = {};
  if (columns.size() != static_cast<std::size_t>(view.num_columns())) {
    return CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH;
  }
  try {
    std::vector<::cudf::column_metadata> metadata;
    metadata.reserve(columns.size());
    for (auto const& column : columns) {
      auto& entry = metadata.emplace_back(std::string{column.name});
      if (column.decimal_precision != 0) entry.precision = column.decimal_precision;
      if (column.utc) entry.timezone = "UTC";
    }
    auto root = ::cudf::to_arrow_schema(view, metadata);
    if (root == nullptr || root->release == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    output->value = root.release();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status to_device(::cudf::table_view const& view, ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref resource,
                       NativeArrowDeviceRoot* output) noexcept
{
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  *output = {};
  try {
    auto root = ::cudf::to_arrow_device(view, stream, resource);
    if (root == nullptr || root->array.release == nullptr) {
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    }
    // cuDF 26.12 populates the stable Arrow Device fields but leaves the
    // future-expansion words indeterminate.  The Arrow C Device ABI requires
    // producers to publish those reserved words as zero.  Normalize the real
    // interop result at this compatibility boundary before the stricter export
    // layer authenticates and exposes it to callers.
    std::fill(std::begin(root->reserved), std::end(root->reserved), 0);
    output->value = root.release();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status release_schema(NativeArrowSchemaRoot* root) noexcept
{
  if (root == nullptr || root->value == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto* value = root->value;
  if (value->release != nullptr) {
    try {
      value->release(value);
    } catch (...) {
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    }
    if (value->release != nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  delete value;
  root->value = nullptr;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_device(NativeArrowDeviceRoot* root) noexcept
{
  if (root == nullptr || root->value == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto* value = root->value;
  if (value->array.release != nullptr) {
    try {
      value->array.release(&value->array);
    } catch (...) {
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    }
    if (value->array.release != nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  delete value;
  root->value = nullptr;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

constexpr NativeArrowInteropOps kRealOps{to_schema, to_device,
                                         release_schema, release_device};

}

NativeArrowInteropOps const& real_native_arrow_interop_ops() noexcept
{
  return kRealOps;
}

}
