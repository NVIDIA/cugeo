// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns a keyless AGGREGATE's SUM state reduction (stage_keyless_reductions.hpp).

#include "stage_plan/stage_keyless_reductions.hpp"

#include "cuda_failure.hpp"

#include <cub/device/device_reduce.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/device_buffer.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

using ColumnPtr = std::unique_ptr<::cudf::column>;

namespace {

// Value i of a column, zero where it is NULL, as `Out`.
template <typename T, typename Out = T>
struct ValidOrZero final {
  T const* data;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  __device__ Out operator()(::cudf::size_type i) const {
    return mask == nullptr || ::cudf::bit_is_set(mask, offset + i) ? static_cast<Out>(data[i])
                                                                   : Out{0};
  }
};

template <typename T, typename Out = T>
ColumnPtr valid_sum_of(::cudf::column_view values, ::cudf::data_type type,
                       ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto out = ::cudf::make_fixed_width_column(type, 1, ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto const input = thrust::make_transform_iterator(
      thrust::make_counting_iterator<::cudf::size_type>(0),
      ValidOrZero<T, Out>{values.data<T>(), values.null_mask(), values.offset()});
  auto* const result = out->mutable_view().data<Out>();
  std::size_t bytes = 0;
  require_cuda(cub::DeviceReduce::Sum(nullptr, bytes, input, result, values.size(), stream.get()),
               "keyless SUM state");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceReduce::Sum(scratch.data(), bytes, input, result, values.size(),
                                      stream.get()),
               "keyless SUM state");
  return out;
}

}

ColumnPtr valid_sum(::cudf::column_view values, ::cudf::data_type type, ::cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr) {
  auto const wide = type.id() == ::cudf::type_id::DECIMAL128;
  if (!wide && type.id() != ::cudf::type_id::INT64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "keyless SUM state type");
  }
  switch (::cudf::size_of(values.type())) {
    case 4:
      if (wide) return valid_sum_of<std::int32_t, __int128_t>(values, type, stream, mr);
      break;
    case 8:
      return wide ? valid_sum_of<std::int64_t, __int128_t>(values, type, stream, mr)
                  : valid_sum_of<std::int64_t>(values, type, stream, mr);
    case 16:
      if (wide) return valid_sum_of<__int128_t>(values, type, stream, mr);
      break;
    default: break;
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "keyless SUM value type");
}

}
