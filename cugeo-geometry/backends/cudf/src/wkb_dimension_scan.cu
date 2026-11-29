// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_dimension_scan.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <cuda/stream_ref>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::uint32_t kMalformed = 1u << 4;

template <class Offset>
struct RowDimension {
  std::uint8_t const* chars;
  Offset const* offsets;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;

  __device__ std::uint32_t operator()(::cudf::size_type row) const {
    auto const index = row + offset;
    if (mask != nullptr && !::cudf::bit_is_set(mask, index)) return 0;
    auto const begin = static_cast<std::int64_t>(offsets[index]);
    auto const end = static_cast<std::int64_t>(offsets[index + 1]);
    if (end - begin < 5) return kMalformed;
    auto const* header = chars + begin;
    std::uint32_t code{};
    if (header[0] == 1) {
      code = std::uint32_t(header[1]) | std::uint32_t(header[2]) << 8 |
             std::uint32_t(header[3]) << 16 | std::uint32_t(header[4]) << 24;
    } else if (header[0] == 0) {
      code = std::uint32_t(header[4]) | std::uint32_t(header[3]) << 8 |
             std::uint32_t(header[2]) << 16 | std::uint32_t(header[1]) << 24;
    } else {
      return kMalformed;
    }
    if ((code & 0xe0000000u) != 0) {  // EWKB flags
      auto const base = code & 0x0fffffffu;
      if (base < 1 || base > 7) return kMalformed;
      bool const z = (code & 0x80000000u) != 0;
      bool const m = (code & 0x40000000u) != 0;
      return 1u << (z && m ? 3 : z ? 1 : m ? 2 : 0);
    }
    auto const dimension = code / 1000;
    auto const base = code % 1000;
    if (dimension > 3 || base < 1 || base > 7) return kMalformed;
    return 1u << dimension;
  }
};

struct BitOr {
  __device__ std::uint32_t operator()(std::uint32_t a, std::uint32_t b) const { return a | b; }
};

template <class Offset>
std::uint32_t reduce(::cudf::column_view const& column, cudaStream_t stream,
                     rmm::device_async_resource_ref resource) {
  ::cudf::strings_column_view const strings{column};
  RowDimension<Offset> const op{
      reinterpret_cast<std::uint8_t const*>(strings.chars_begin(::cuda::stream_ref{stream})),
      static_cast<Offset const*>(cugeo::geometry::cudf_interop::offsets_origin(strings.offsets())),
      column.null_mask(), column.offset()};
  auto const input = ::cuda::make_transform_iterator(::cuda::counting_iterator<::cudf::size_type>{0}, op);
  auto const rows = column.size();
  rmm::device_buffer result{sizeof(std::uint32_t), stream, resource};
  std::size_t temporary_bytes{};
  require_cuda(cub::DeviceReduce::Reduce(nullptr, temporary_bytes, input,
                                         static_cast<std::uint32_t*>(result.data()), rows, BitOr{},
                                         std::uint32_t{0}, stream), "WKB dimension scan sizing");
  rmm::device_buffer temporary{temporary_bytes, stream, resource};
  require_cuda(cub::DeviceReduce::Reduce(temporary.data(), temporary_bytes, input,
                                         static_cast<std::uint32_t*>(result.data()), rows, BitOr{},
                                         std::uint32_t{0}, stream), "WKB dimension scan");
  std::uint32_t mask{};
  require_cuda(cudaMemcpyAsync(&mask, result.data(), sizeof(mask), cudaMemcpyDeviceToHost, stream),
               "WKB dimension scan readback");
  require_cuda(cudaStreamSynchronize(stream), "WKB dimension scan readback");
  return mask;
}

}

std::uint32_t scan_wkb_dimensions(::cudf::column_view const& column, cudaStream_t stream,
                                  rmm::device_async_resource_ref resource) {
  if (column.type().id() != ::cudf::type_id::STRING)
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "WKB dimension scan column is not binary");
  if (column.size() == 0) return 0;
  auto const offsets = ::cudf::strings_column_view{column}.offsets();
  if (offsets.type().id() == ::cudf::type_id::INT64)
    return reduce<std::int64_t>(column, stream, resource);
  return reduce<std::int32_t>(column, stream, resource);
}

}
