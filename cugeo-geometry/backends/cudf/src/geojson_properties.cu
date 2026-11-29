// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geojson_properties.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "parquet_column_view.hpp"

#include <cudf/utilities/bit.hpp>

#include <cub/device/device_scan.cuh>
#include <cuda/iterator>
#include <cuda_runtime_api.h>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::geojson {
namespace {

__device__ constexpr char kPrefix[] = "{\"i\":";     // then the id
__device__ constexpr char kMiddle[] = ",\"p\":";     // then the properties
__device__ constexpr char kSuffix[] = "}\n";
constexpr std::uint64_t kFixed = 5 + 5 + 2;

__device__ __forceinline__ bool null_properties(std::uint8_t const* chars, std::uint64_t begin,
                                                std::uint64_t end) {
  return end - begin == 4 && chars[begin] == 'n';
}

// Length of line k, and 0 for k == features (the scan's total slot).
struct LineBytes {
  std::uint8_t const* chars;
  std::uint64_t const* ids;
  std::uint64_t const* properties;
  std::uint64_t features;
  __device__ std::uint64_t operator()(std::uint64_t k) const {
    if (k >= features) return 0;
    std::uint64_t const id = ids[2 * k + 1] - ids[2 * k];
    std::uint64_t const pb = properties[2 * k], pe = properties[2 * k + 1];
    std::uint64_t const p = pe == pb || null_properties(chars, pb, pe) ? 2 : pe - pb;
    return kFixed + (id ? id : 4) + p;
  }
};

__device__ __forceinline__ void copy_value(std::uint8_t* out, std::uint8_t const* in, std::uint64_t n,
                                           unsigned lane) {
  for (std::uint64_t i = lane; i < n; i += 32) {
    std::uint8_t const c = in[i];
    out[i] = c == '\n' || c == '\r' ? std::uint8_t{' '} : c;
  }
}
__device__ __forceinline__ void copy_literal(std::uint8_t* out, char const* in, unsigned n, unsigned lane) {
  if (lane < n) out[lane] = static_cast<std::uint8_t>(in[lane]);
}

// One warp per line.
__global__ void write_lines(std::uint8_t const* chars, std::uint64_t const* ids,
                            std::uint64_t const* properties, std::uint64_t const* offsets,
                            std::uint64_t features, std::uint8_t* lines) {
  unsigned const lane = threadIdx.x % 32;
  std::uint64_t const warps = std::uint64_t{gridDim.x} * (blockDim.x / 32);
  for (std::uint64_t k = (std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x) / 32; k < features;
       k += warps) {
    std::uint8_t* out = lines + offsets[k];
    std::uint64_t const ib = ids[2 * k], ie = ids[2 * k + 1];
    std::uint64_t const pb = properties[2 * k], pe = properties[2 * k + 1];
    copy_literal(out, kPrefix, 5, lane);
    out += 5;
    if (ie == ib) {
      copy_literal(out, "null", 4, lane);
      out += 4;
    } else {
      copy_value(out, chars + ib, ie - ib, lane);
      out += ie - ib;
    }
    copy_literal(out, kMiddle, 5, lane);
    out += 5;
    if (pe == pb || null_properties(chars, pb, pe)) {
      copy_literal(out, "{}", 2, lane);
      out += 2;
    } else {
      copy_value(out, chars + pb, pe - pb, lane);
      out += pe - pb;
    }
    copy_literal(out, kSuffix, 2, lane);
  }
}

__device__ __forceinline__ bool digit(char c) { return c >= '0' && c <= '9'; }

// Kind of one raw JSON value token (as the reader returns it with quotes
// kept; a forced-string object or array keeps only its first byte).
__device__ std::uint32_t classify(std::uint8_t const* token, std::uint64_t n) {
  if (n == 0) return kOther;
  auto const* s = reinterpret_cast<char const*>(token);
  char const c = s[0];
  if (c == '"') return kString;
  if (c == '{' || c == '[') return kNested;
  if (c == 't' || c == 'f') return kBoolean;
  if (c != '-' && !digit(c)) return kOther;
  std::uint64_t const i = c == '-' ? 1 : 0;
  bool integral = true;
  for (std::uint64_t k = i; k < n; ++k)
    if (!digit(s[k])) integral = false;
  if (!integral) return kFraction;
  // int64: at most 19 digits, compared with 9223372036854775807 (or ...808
  // when negative).
  std::uint64_t const digits = n - i;
  if (digits < 19) return kInteger;
  if (digits > 19) return kBigInteger;
  char const* limit = c == '-' ? "9223372036854775808" : "9223372036854775807";
  for (int k = 0; k < 19; ++k) {
    if (s[i + k] < limit[k]) return kInteger;
    if (s[i + k] > limit[k]) return kBigInteger;
  }
  return kInteger;
}

// Raw buffers avoid uploading a column_device_view descriptor.
template <class Offset>
__global__ void classify_rows(std::uint8_t const* chars, Offset const* offsets,
                              ::cudf::bitmask_type const* mask, std::uint64_t bit_offset,
                              std::uint64_t rows, std::uint32_t* kinds) {
  std::uint32_t local = 0;
  for (std::uint64_t row = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; row < rows;
       row += std::uint64_t{gridDim.x} * blockDim.x) {
    std::uint64_t const bit = bit_offset + row;
    if (mask != nullptr && !((mask[bit / 32] >> (bit % 32)) & 1u)) continue;
    auto const begin = static_cast<std::uint64_t>(offsets[row]);
    local |= classify(chars + begin, static_cast<std::uint64_t>(offsets[row + 1]) - begin);
  }
  for (int offset = 16; offset > 0; offset /= 2) local |= __shfl_down_sync(0xffffffffu, local, offset);
  if (threadIdx.x % 32 == 0 && local) atomicOr(kinds, local);
}

unsigned grid_for(std::uint64_t n, unsigned block) {
  std::uint64_t const blocks = (n + block - 1) / block;
  return static_cast<unsigned>(blocks == 0 ? 1 : blocks > 65535 ? 65535 : blocks);
}

}

rmm::device_buffer build_lines(std::uint8_t const* chars, std::uint64_t const* id_spans,
                               std::uint64_t const* property_spans, std::uint64_t features,
                               ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  if (features == 0) return rmm::device_buffer{0, stream, resource};
  auto const s = stream.get();
  rmm::device_uvector<std::uint64_t> offsets(features + 1, stream, resource);
  // Exclusive sum of the line lengths; the extra element receives the total.
  auto lengths = ::cuda::make_transform_iterator(::cuda::counting_iterator<std::uint64_t>{0},
                                               LineBytes{chars, id_spans, property_spans, features});
  std::size_t temp_bytes = 0;
  require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, lengths, offsets.data(),
                                             static_cast<std::int64_t>(features + 1), s),
               "GeoJSON line scan");
  rmm::device_buffer temp{temp_bytes, stream, resource};
  require_cuda(cub::DeviceScan::ExclusiveSum(temp.data(), temp_bytes, lengths, offsets.data(),
                                             static_cast<std::int64_t>(features + 1), s),
               "GeoJSON line scan");
  std::uint64_t total = 0;
  require_cuda(cudaMemcpyAsync(&total, offsets.data() + features, sizeof(total),
                               cudaMemcpyDeviceToHost, s),
               "GeoJSON line total");
  require_cuda(cudaStreamSynchronize(s), "GeoJSON line total");
  rmm::device_buffer lines{total, stream, resource};
  write_lines<<<grid_for(features * 32, 256), 256, 0, s>>>(
      chars, id_spans, property_spans, offsets.data(), features,
      static_cast<std::uint8_t*>(lines.data()));
  require_cuda(cudaGetLastError(), "GeoJSON line write");
  return lines;
}

std::uint32_t token_kinds(::cudf::column_view const& strings, ::cuda::stream_ref stream) {
  if (strings.size() == 0) return 0;
  auto const s = stream.get();
  // Memset initializes in stream order without a host-source lifetime.
  // RMM host copies use cudaMemcpyBatchAsync; initcheck requires 2026.3
  // to track those writes.
  rmm::device_scalar<std::uint32_t> kinds{stream};
  kinds.set_value_to_zero_async(stream);
  auto const text = parquet_byte_span(strings, false, stream);
  if (text.offsets == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON token column layout");
  auto const rows = static_cast<std::uint64_t>(strings.size());
  auto const bit_offset = static_cast<std::uint64_t>(strings.offset());
  auto const grid = grid_for(rows, 256);
  if (text.offset_width == 8)
    classify_rows<<<grid, 256, 0, s>>>(text.chars, static_cast<std::int64_t const*>(text.offsets),
                                       strings.null_mask(), bit_offset, rows, kinds.data());
  else
    classify_rows<<<grid, 256, 0, s>>>(text.chars, static_cast<std::int32_t const*>(text.offsets),
                                       strings.null_mask(), bit_offset, rows, kinds.data());
  require_cuda(cudaGetLastError(), "GeoJSON token kinds");
  return kinds.value(stream);
}

}
