// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_timestamp_rounding.hpp"

#include "api_boundary.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>

#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {
namespace {

struct RoundHalfEven final {
  __device__ std::int64_t operator()(std::int64_t nanoseconds) const {
    // Floor division, so the remainder is in [0, 1000) for either sign.
    auto quotient = nanoseconds / 1000;
    auto remainder = nanoseconds % 1000;
    if (remainder < 0) {
      remainder += 1000;
      quotient -= 1;
    }
    if (remainder > 500 || (remainder == 500 && (quotient & 1) != 0)) ++quotient;
    return quotient;
  }
};

}

std::unique_ptr<::cudf::column> round_nanoseconds_to_microseconds(
    ::cudf::column_view const& nanoseconds, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (nanoseconds.type().id() != ::cudf::type_id::TIMESTAMP_NANOSECONDS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nanosecond timestamp column");
  }
  auto output = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::TIMESTAMP_MICROSECONDS}, nanoseconds.size(),
      ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (nanoseconds.nullable()) {
    output->set_null_mask(::cudf::copy_bitmask(nanoseconds, stream, mr),
                          nanoseconds.null_count());
  }
  if (nanoseconds.size() != 0) {
    // NULL rows round their payload too: it stays deterministic.
    auto const* input = nanoseconds.head<std::int64_t>() + nanoseconds.offset();
    thrust::transform(thrust::cuda::par_nosync.on(stream.get()), input,
                      input + nanoseconds.size(),
                      output->mutable_view().head<std::int64_t>(), RoundHalfEven{});
  }
  return output;
}

}
