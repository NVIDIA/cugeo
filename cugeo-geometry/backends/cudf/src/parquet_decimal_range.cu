// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_decimal.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>

#include <cstdint>
#include <type_traits>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::int64_t kNone = kNoDecimalOverflow;

__int128_t power_of_ten(std::int32_t exponent) {
  __int128_t value = 1;
  for (std::int32_t at = 0; at < exponent; ++at) value *= 10;
  return value;
}

__device__ bool present(::cudf::bitmask_type const* mask, ::cudf::size_type index) {
  return mask == nullptr || ::cudf::bit_is_set(mask, index);
}

template <class Rep>
struct Overflow final {
  Rep const* values;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  __int128_t bound;
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    if (!present(mask, offset + row)) return kNone;
    auto const value = static_cast<__int128_t>(values[offset + row]);
    return value >= bound || value <= -bound ? row : kNone;
  }
};

template <class Offset, class Rep>
struct DecodeBytes final {
  std::uint8_t const* chars;
  Offset const* offsets;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  __int128_t bound;
  Rep* output;
  // The reduction reads every row at least once; a row read again writes the
  // same value, so the decode is complete when the reduction is.
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    output[row] = 0;
    if (!present(mask, offset + row)) return kNone;
    auto const begin = offsets[offset + row];
    auto const length = offsets[offset + row + 1] - begin;
    if (length <= 0) return kNone;
    auto const* bytes = chars + begin;
    std::uint8_t const sign = (bytes[0] & 0x80) != 0 ? 0xFF : 0x00;
    // A value longer than 16 bytes fits only when its leading bytes repeat
    // the sign and the 16 kept bytes carry it.
    Offset const lead = length > 16 ? length - 16 : 0;
    for (Offset at = 0; at < lead; ++at)
      if (bytes[at] != sign) return row;
    auto bits = sign != 0 ? ~__uint128_t{0} : __uint128_t{0};
    for (Offset at = lead; at < length; ++at) bits = (bits << 8) | bytes[at];
    auto const value = static_cast<__int128_t>(bits);
    if ((value < 0) != (sign != 0) || value >= bound || value <= -bound) return row;
    output[row] = static_cast<Rep>(value);
    return kNone;
  }
};

template <class Op>
void reduce_min_into(Op op, ::cudf::size_type rows, std::int64_t* output, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource, char const* what) {
  if (rows == 0) return;
  auto const input = ::cuda::make_transform_iterator(::cuda::counting_iterator<::cudf::size_type>{0}, op);
  std::size_t temporary_bytes{};
  require_cuda(cub::DeviceReduce::Min(nullptr, temporary_bytes, input, output, rows, stream.get()),
               what);
  rmm::device_buffer temporary{temporary_bytes, stream, resource};
  require_cuda(cub::DeviceReduce::Min(temporary.data(), temporary_bytes, input, output, rows,
                                      stream.get()),
               what);
}

template <class Rep>
void check(::cudf::column_view const& decimals, __int128_t bound, std::int64_t* failure,
           ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  reduce_min_into(Overflow<Rep>{decimals.head<Rep>(), decimals.null_mask(), decimals.offset(),
                                bound},
                  decimals.size(), failure, stream, resource, "check Parquet decimal precision");
}

template <class Rep>
void decode(::cudf::strings_column_view const& strings, __int128_t bound, void* output,
            std::int64_t* failure, ::cuda::stream_ref stream,
            rmm::device_async_resource_ref resource) {
  auto const* chars = reinterpret_cast<std::uint8_t const*>(strings.chars_begin(stream));
  auto const offsets = strings.offsets();
  auto const run = [&](auto const* typed) {
    using Offset = std::remove_cv_t<std::remove_pointer_t<decltype(typed)>>;
    reduce_min_into(DecodeBytes<Offset, Rep>{chars, typed, strings.null_mask(), strings.offset(),
                                             bound, static_cast<Rep*>(output)},
                    strings.size(), failure, stream, resource, "decode Parquet decimal bytes");
  };
  if (offsets.type().id() == ::cudf::type_id::INT64)
    run(offsets.head<std::int64_t>() + offsets.offset());
  else
    run(offsets.head<std::int32_t>() + offsets.offset());
}

}

void find_decimal_overflow(::cudf::column_view const& decimals, std::int32_t precision,
                           std::int64_t* failure, ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref resource) {
  if (precision < 1 || precision > 38)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet decimal precision check");
  auto const bound = power_of_ten(precision);
  switch (decimals.type().id()) {
    case ::cudf::type_id::DECIMAL32: check<std::int32_t>(decimals, bound, failure, stream, resource); break;
    case ::cudf::type_id::DECIMAL64: check<std::int64_t>(decimals, bound, failure, stream, resource); break;
    case ::cudf::type_id::DECIMAL128: check<__int128_t>(decimals, bound, failure, stream, resource); break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet decimal precision check");
  }
}

std::unique_ptr<::cudf::column> decode_byte_array_decimals(
    ::cudf::column_view const& bytes, ::cudf::data_type type, std::int32_t precision,
    std::int64_t* failure, ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  if (bytes.type().id() != ::cudf::type_id::STRING || precision < 1 || precision > 38 ||
      (type.id() != ::cudf::type_id::DECIMAL64 && type.id() != ::cudf::type_id::DECIMAL128))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet BYTE_ARRAY decimal decode");
  auto const rows = bytes.size();
  auto const wide = type.id() == ::cudf::type_id::DECIMAL128;
  rmm::device_buffer values{static_cast<std::size_t>(rows) * (wide ? 16 : 8), stream, resource};
  if (rows != 0) {
    ::cudf::strings_column_view const strings{bytes};
    auto const bound = power_of_ten(precision);
    if (wide)
      decode<__int128_t>(strings, bound, values.data(), failure, stream, resource);
    else
      decode<std::int64_t>(strings, bound, values.data(), failure, stream, resource);
  }
  auto mask = bytes.nullable() ? ::cudf::copy_bitmask(bytes, stream, resource) : rmm::device_buffer{};
  return std::make_unique<::cudf::column>(type, rows, std::move(values), std::move(mask),
                                        bytes.null_count());
}

}
