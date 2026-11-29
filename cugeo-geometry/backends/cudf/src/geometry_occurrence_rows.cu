// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "arrow_table_import.hpp"

#include <rmm/exec_policy.hpp>
#include <thrust/count.h>

namespace cugeo::geometry::cudf::detail {
namespace {

struct OutsideSource final {
  std::uint64_t extent;
  __device__ bool operator()(std::uint64_t row) const {
    return row != UINT64_MAX && row >= extent;
  }
};

}

bool geometry_occurrence_rows_in_range(
    std::uint64_t const* rows, std::uint64_t count, std::uint64_t source_rows,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  return count == 0 || thrust::count_if(rmm::exec_policy_nosync(stream, resource),
      rows, rows + count, OutsideSource{source_rows}) == 0;
}

}
