// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <cstdint>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

// CPU-only Arrow layout admission shared by gather and paired input binding.
// Buffer residency, readiness and source positions remain native/SDK-owned.
inline ArrowDeviceArray const& geometry_occurrence_array(void const* schema_record,
                                                         void const* array_record) {
  if (!schema_record || !array_record)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrence records");
  auto const& schema = *static_cast<ArrowSchema const*>(schema_record);
  auto const& device = *static_cast<ArrowDeviceArray const*>(array_record);
  auto const& array = device.array;
  if (!schema.release || !schema.format || std::string_view{schema.format} != "L" ||
      schema.n_children != 0 || schema.dictionary || !array.release ||
      array.length < 0 || array.offset < 0 || array.null_count != 0 ||
      array.n_buffers != 2 || !array.buffers || array.n_children != 0 ||
      array.dictionary || (array.length != 0 && !array.buffers[1]) ||
      device.device_type != ARROW_DEVICE_CUDA)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "geometry occurrence map must be a nonnullable CUDA uint64 column");
  return device;
}

}  // namespace cugeo::geometry::cudf::detail
