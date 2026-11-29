// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "host_group_keys.hpp"

#include "api_boundary.hpp"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <cudf/interop.hpp>

#include <cstring>

namespace cugeo::geometry::cudf::detail {

HostGroupKeys host_group_keys(::cudf::column_view const& keys, ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource) {
  if (keys.type().id() != ::cudf::type_id::INT64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "group keys must be INT64");
  }
  HostGroupKeys result;
  auto const rows = static_cast<std::size_t>(keys.size());
  result.values.resize(rows);
  result.validity.assign(rows, 1);
  if (rows == 0) return result;
  auto const host = ::cudf::to_arrow_host(keys, stream, resource);
  auto const& array = host->array;
  if (host->device_type != ARROW_DEVICE_CPU || array.length != static_cast<std::int64_t>(rows) ||
      array.n_buffers != 2 || array.buffers[1] == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "group key host copy");
  }
  auto const offset = static_cast<std::size_t>(array.offset);
  std::memcpy(result.values.data(),
              static_cast<std::int64_t const*>(array.buffers[1]) + offset,
              rows * sizeof(std::int64_t));
  if (array.null_count != 0 && array.buffers[0] != nullptr) {
    auto const* bits = static_cast<std::uint8_t const*>(array.buffers[0]);
    for (std::size_t row = 0; row < rows; ++row) {
      auto const bit = offset + row;
      result.validity[row] = static_cast<std::uint8_t>((bits[bit / 8] >> (bit % 8)) & 1u);
    }
  }
  return result;
}

}
