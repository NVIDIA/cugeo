// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The SDK outcomes the decode tests force, and the cugeo_geometry_cudf_status a source
// reports for each in its context (sdk_status_expectations.hpp). Shared by the
// CPU mapper test and the live source tests.
#pragma once

#include "sdk_status_expectations.hpp"
#include "cugeo/geometry/cudf/api.h"
#include "status_classes.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <vector>

namespace sdk_decode_fault {

// One forced SDK outcome. A success carries no output handle, which the SDK
// never does (it publishes the handle on every success). `message` is the
// diagnostic text; no class depends on it.
struct Fault final {
  char const* name;
  cugeo_geometry_cuda_status status;
  char const* message;
};

using sdk_status_expectations::Context;

// One fault per status of cugeo/geometry/cuda/api.h, named by and carrying its
// enumerator (a success carries no message), then a device error whose message
// names memory and statuses the SDK does not define.
inline std::vector<Fault> const kFaults = [] {
  std::vector<Fault> result;
  for (auto const& row : cugeo::geometry::cudf::detail::kSdkStatusRows)
    result.push_back({row.name, row.status, row.status == CUGEO_GEOMETRY_CUDA_SUCCESS ? "" : row.name});
  result.push_back({"device error naming out of memory", CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "out of memory"});
  result.push_back({"undefined status 4", cugeo_geometry_cuda_status{4}, "undefined"});
  result.push_back({"undefined status 999", cugeo_geometry_cuda_status{999}, "undefined"});
  return result;
}();

// The cugeo_geometry_cudf_status a failure with fault.status reports in context.
inline cugeo_geometry_cudf_status expected(Fault const& fault, Context context) {
  return sdk_status_expectations::expected(fault.status, context);
}

}
