// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::test {

// Host-only snapshot: physical offsets plus logical row boundaries, validity and
// present bytes. NULL payload and mask padding are excluded; no device owner is held.
struct HostColumn final {
  std::uint32_t offset_width{};
  std::vector<std::int64_t> offsets;
  std::vector<std::uint8_t> valid;
  std::vector<std::uint64_t> row_offsets;
  std::vector<std::uint8_t> bytes;

  bool operator==(HostColumn const&) const = default;
  // Logical equality ignores physical offset widths, origins and NULL spans.
  bool same_rows(HostColumn const& other) const {
    return valid == other.valid && row_offsets == other.row_offsets && bytes == other.bytes;
  }
};

// Views must share one nonzero CUDA context and producer stream, as columns of
// one source table do (api.h). Queue every copy before one stream wait; retain
// all host destinations until then and restore the caller's current context.
inline std::vector<HostColumn> read_columns(
    std::span<cugeo_geometry_cudf_table_cuda_column_view const> views) {
  assert(!views.empty());
  auto const context = reinterpret_cast<CUcontext>(views.front().cuda.cuda_context);
  auto const stream = reinterpret_cast<cudaStream_t>(views.front().cuda.producer_handle);
  assert(context != nullptr && stream != nullptr);
  struct Buffers final {
    std::vector<std::uint8_t> mask, values, offsets, chars;
  };
  std::vector<Buffers> buffers(views.size());
  for (std::size_t at = 0; at < views.size(); ++at) {
    auto const& view = views[at];
    assert(view.cuda.producer_kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM);
    assert(view.cuda.cuda_context == views.front().cuda.cuda_context);
    assert(view.cuda.producer_handle == views.front().cuda.producer_handle);
    assert(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID ||
           view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0);
    auto const mask_bytes = view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID
                                ? 0 : (view.validity.bit_offset + view.row_count + 7) / 8;
    buffers[at].mask.resize(mask_bytes);
    buffers[at].values.resize(view.values_bytes);
    buffers[at].offsets.resize(view.offsets_bytes);
    buffers[at].chars.resize(view.chars_bytes);
  }
  assert(cuCtxPushCurrent(context) == CUDA_SUCCESS);
  auto copy = [&](auto& target, void const* source) {
    if (!target.empty())
      assert(cudaMemcpyAsync(target.data(), source, target.size(),
                             cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  };
  for (std::size_t at = 0; at < views.size(); ++at) {
    copy(buffers[at].mask, views[at].validity.data);
    copy(buffers[at].values, views[at].values);
    copy(buffers[at].offsets, views[at].offsets);
    copy(buffers[at].chars, views[at].chars);
  }
  assert(cudaStreamSynchronize(stream) == cudaSuccess);
  CUcontext popped{};
  assert(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == context);

  std::vector<HostColumn> results(views.size());
  for (std::size_t at = 0; at < views.size(); ++at) {
    auto const& view = views[at];
    auto const& raw = buffers[at];
    auto& result = results[at];
    result.offset_width = view.offset_width;
    auto const variable = !raw.offsets.empty();
    if (variable) {
      assert(view.offset_width == 4 || view.offset_width == 8);
      assert(raw.offsets.size() == (view.row_count + 1) * view.offset_width);
      result.offsets.resize(view.row_count + 1);
      for (std::uint64_t row = 0; row <= view.row_count; ++row) {
        std::int64_t value{};
        if (view.offset_width == 4) {
          std::int32_t narrow{};
          std::memcpy(&narrow, raw.offsets.data() + row * 4, 4);
          value = narrow;
        } else {
          std::memcpy(&value, raw.offsets.data() + row * 8, 8);
        }
        assert(value >= 0 && static_cast<std::uint64_t>(value) <= raw.chars.size());
        if (row != 0) assert(result.offsets[row - 1] <= value);
        result.offsets[row] = value;
      }
    }
    auto const& payload = variable ? raw.chars : raw.values;
    auto const width = view.row_count == 0 ? 0 : raw.values.size() / view.row_count;
    if (!variable && view.row_count != 0)
      assert(width != 0 && raw.values.size() == width * view.row_count);
    result.valid.resize(view.row_count);
    result.row_offsets.resize(view.row_count + 1);
    result.bytes.resize(payload.size());
    std::uint64_t position{};
    for (std::uint64_t row = 0; row < view.row_count; ++row) {
      auto const bit = view.validity.bit_offset + row;
      auto const valid = raw.mask.empty() || (raw.mask[bit / 8] & (1U << (bit % 8))) != 0;
      result.valid[row] = valid;
      if (valid) {
        auto const start = variable ? result.offsets[row] : row * width;
        auto const size = variable ? result.offsets[row + 1] - start : width;
        assert(size <= result.bytes.size() - position);
        if (size != 0)
          std::memcpy(result.bytes.data() + position, payload.data() + start, size);
        position += size;
      }
      result.row_offsets[row + 1] = position;
    }
    result.bytes.resize(position);
  }
  return results;
}

inline HostColumn read_column(cugeo_geometry_cudf_table_cuda_column_view const& view) {
  auto columns = read_columns({&view, 1});
  return std::move(columns.front());
}

}
