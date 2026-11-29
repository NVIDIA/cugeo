// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns a keyless AGGREGATE's MIN and MAX reductions (stage_keyless_reductions.hpp).

#include "stage_plan/stage_keyless_reductions.hpp"

#include "cuda_failure.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_reduce.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

using ColumnPtr = std::unique_ptr<::cudf::column>;

namespace {

template <typename T>
constexpr T highest() {
  if constexpr (std::is_same_v<T, __int128_t>) {
    return static_cast<__int128_t>(~__uint128_t{0} >> 1);
  } else {
    return std::numeric_limits<T>::max();
  }
}

template <typename T>
constexpr T lowest() {
  if constexpr (std::is_same_v<T, __int128_t>) {
    return -highest<__int128_t>() - 1;
  } else {
    return std::numeric_limits<T>::lowest();
  }
}

// Value i of a column, `identity` where it is NULL.
template <typename T>
struct ValidOr final {
  T const* data;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  T identity;
  __device__ T operator()(::cudf::size_type i) const {
    return mask == nullptr || ::cudf::bit_is_set(mask, offset + i) ? data[i] : identity;
  }
};

template <bool Maximum>
struct Extreme final {
  template <typename T>
  __device__ T operator()(T const& a, T const& b) const {
    return Maximum ? (a < b ? b : a) : (b < a ? b : a);
  }
};

template <typename T, bool Maximum>
ColumnPtr valid_extreme_of(::cudf::column_view values, ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr) {
  auto out = ::cudf::make_fixed_width_column(values.type(), 1, ::cudf::mask_state::UNALLOCATED,
                                           stream, mr);
  auto const identity = Maximum ? lowest<T>() : highest<T>();
  auto const input = thrust::make_transform_iterator(
      thrust::make_counting_iterator<::cudf::size_type>(0),
      ValidOr<T>{values.data<T>(), values.null_mask(), values.offset(), identity});
  auto* const result = out->mutable_view().data<T>();
  std::size_t bytes = 0;
  require_cuda(cub::DeviceReduce::Reduce(nullptr, bytes, input, result, values.size(),
                                         Extreme<Maximum>{}, identity, stream.get()),
               "keyless MIN/MAX state");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceReduce::Reduce(scratch.data(), bytes, input, result, values.size(),
                                         Extreme<Maximum>{}, identity, stream.get()),
               "keyless MIN/MAX state");
  return out;
}

template <typename T>
ColumnPtr valid_extreme_as(::cudf::column_view values, bool maximum, ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr) {
  return maximum ? valid_extreme_of<T, true>(values, stream, mr)
                 : valid_extreme_of<T, false>(values, stream, mr);
}

}

ColumnPtr valid_extreme(::cudf::column_view values, bool maximum, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) {
  using ::cudf::type_id;
  auto const id = values.type().id();
  switch (id) {
    case type_id::INT8:
    case type_id::INT16:
    case type_id::INT32:
    case type_id::INT64:
    case type_id::UINT8:
    case type_id::UINT16:
    case type_id::UINT32:
    case type_id::UINT64:
    case type_id::BOOL8:
    case type_id::TIMESTAMP_DAYS:
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
    case type_id::DURATION_DAYS:
    case type_id::DURATION_SECONDS:
    case type_id::DURATION_MILLISECONDS:
    case type_id::DURATION_MICROSECONDS:
    case type_id::DURATION_NANOSECONDS:
    case type_id::DECIMAL32:
    case type_id::DECIMAL64:
    case type_id::DECIMAL128:
      break;
    default:
      return nullptr;
  }
  switch (id) {
    case type_id::INT8: return valid_extreme_as<std::int8_t>(values, maximum, stream, mr);
    case type_id::INT16: return valid_extreme_as<std::int16_t>(values, maximum, stream, mr);
    case type_id::UINT8:
    case type_id::BOOL8: return valid_extreme_as<std::uint8_t>(values, maximum, stream, mr);
    case type_id::UINT16: return valid_extreme_as<std::uint16_t>(values, maximum, stream, mr);
    case type_id::UINT32: return valid_extreme_as<std::uint32_t>(values, maximum, stream, mr);
    case type_id::UINT64: return valid_extreme_as<std::uint64_t>(values, maximum, stream, mr);
    case type_id::DECIMAL128: return valid_extreme_as<__int128_t>(values, maximum, stream, mr);
    default:
      // Every other admitted type stores a signed 32- or 64-bit integer.
      return ::cudf::size_of(values.type()) == 4
                 ? valid_extreme_as<std::int32_t>(values, maximum, stream, mr)
                 : valid_extreme_as<std::int64_t>(values, maximum, stream, mr);
  }
}

namespace {

// Row i of a STRING column when it is non-NULL, else -1 (no winner).
struct ValidRow final {
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  __device__ ::cudf::size_type operator()(::cudf::size_type i) const {
    return mask == nullptr || ::cudf::bit_is_set(mask, offset + i) ? i : -1;
  }
};

// The row of the smaller (or larger) string of two rows, -1 losing; equal
// strings keep the lower row, so the reduction is associative.
template <typename Offset>
struct TextWinner final {
  char const* chars;
  Offset const* offsets;
  bool maximum;
  __device__ ::cudf::string_view at(::cudf::size_type row) const {
    auto const begin = offsets[row];
    return {chars + begin, static_cast<::cudf::size_type>(offsets[row + 1] - begin)};
  }
  __device__ ::cudf::size_type operator()(::cudf::size_type a, ::cudf::size_type b) const {
    if (a < 0) return b;
    if (b < 0) return a;
    auto const order = at(a).compare(at(b));
    if (order == 0) return a < b ? a : b;
    return (maximum ? order > 0 : order < 0) ? a : b;
  }
};

// Bytes [begin, end) of row `*winner` of the column.
template <typename Offset>
struct WinnerBytes final {
  Offset const* offsets;
  ::cudf::size_type const* winner;
  std::int64_t* bounds;
  __device__ void operator()(int) const {
    bounds[0] = static_cast<std::int64_t>(offsets[*winner]);
    bounds[1] = static_cast<std::int64_t>(offsets[*winner + 1]);
  }
};

// The offsets {0, end - begin} of a one-row strings column from `bounds`.
template <typename Offset>
struct OneRowOffsets final {
  Offset* offsets;
  std::int64_t const* bounds;
  __device__ void operator()(int) const {
    offsets[0] = 0;
    offsets[1] = static_cast<Offset>(bounds[1] - bounds[0]);
  }
};

template <typename Offset>
ColumnPtr one_row_offsets(::cudf::type_id id, std::int64_t const* bounds, ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr) {
  auto offsets = ::cudf::make_numeric_column(::cudf::data_type{id}, 2, ::cudf::mask_state::UNALLOCATED,
                                           stream, mr);
  require_cuda(cub::DeviceFor::Bulk(1, OneRowOffsets<Offset>{offsets->mutable_view().data<Offset>(),
                                                             bounds},
                                    stream.get()),
               "keyless text MIN/MAX offsets");
  return offsets;
}

template <typename Offset>
void text_winner(::cudf::column_view values, bool maximum, ::cudf::size_type* winner,
                 std::int64_t* bounds, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr) {
  ::cudf::strings_column_view const text{values};
  // Row i's offset is offsets[values.offset() + i].
  auto const* offsets = text.offsets().data<Offset>() + values.offset();
  auto const input =
      thrust::make_transform_iterator(thrust::make_counting_iterator<::cudf::size_type>(0),
                                      ValidRow{values.null_mask(), values.offset()});
  TextWinner<Offset> const op{text.chars_begin(stream), offsets, maximum};
  std::size_t bytes = 0;
  require_cuda(cub::DeviceReduce::Reduce(nullptr, bytes, input, winner, values.size(), op,
                                         ::cudf::size_type{-1}, stream.get()),
               "keyless text MIN/MAX state");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceReduce::Reduce(scratch.data(), bytes, input, winner, values.size(), op,
                                         ::cudf::size_type{-1}, stream.get()),
               "keyless text MIN/MAX state");
  require_cuda(cub::DeviceFor::Bulk(1, WinnerBytes<Offset>{offsets, winner, bounds},
                                    stream.get()),
               "keyless text MIN/MAX state");
}

}

std::vector<ColumnPtr> text_extremes(std::vector<::cudf::column_view> const& columns,
                                     std::vector<bool> const& maximum, ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr) {
  auto const count = columns.size();
  rmm::device_uvector<::cudf::size_type> winners(count, stream, mr);
  rmm::device_uvector<std::int64_t> device_bounds(2 * count, stream, mr);
  for (std::size_t j = 0; j < count; ++j) {
    auto const& values = columns[j];
    if (values.type().id() != ::cudf::type_id::STRING || values.null_count() == values.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "keyless text MIN/MAX state");
    }
    auto const wide = ::cudf::strings_column_view{values}.offsets().type().id() ==
                      ::cudf::type_id::INT64;
    (wide ? text_winner<std::int64_t> : text_winner<std::int32_t>)(
        values, maximum[j], winners.data() + j, device_bounds.data() + 2 * j, stream, mr);
  }
  std::vector<std::int64_t> bounds(2 * count);
  require_cuda(cudaMemcpyAsync(bounds.data(), device_bounds.data(),
                               bounds.size() * sizeof(std::int64_t), cudaMemcpyDeviceToHost,
                               stream.get()),
               "keyless text MIN/MAX bytes");
  require_cuda(cudaStreamSynchronize(stream.get()), "keyless text MIN/MAX bytes");
  std::vector<ColumnPtr> out;
  out.reserve(count);
  for (std::size_t j = 0; j < count; ++j) {
    auto const length = bounds[2 * j + 1] - bounds[2 * j];
    rmm::device_buffer chars(static_cast<std::size_t>(length), stream, mr);
    if (length != 0) {
      require_cuda(cudaMemcpyAsync(chars.data(),
                                   ::cudf::strings_column_view{columns[j]}.chars_begin(stream) +
                                       bounds[2 * j],
                                   static_cast<std::size_t>(length), cudaMemcpyDeviceToDevice,
                                   stream.get()),
                   "keyless text MIN/MAX copy");
    }
    auto const* row_bounds = device_bounds.data() + 2 * j;
    auto offsets = length > std::numeric_limits<std::int32_t>::max()
                       ? one_row_offsets<std::int64_t>(::cudf::type_id::INT64, row_bounds, stream, mr)
                       : one_row_offsets<std::int32_t>(::cudf::type_id::INT32, row_bounds, stream, mr);
    out.push_back(::cudf::make_strings_column(1, std::move(offsets), std::move(chars), 0, {}));
  }
  return out;
}

}
