// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_ordered_float8.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "postgres_float8_accum.cuh"

#include <cub/device/device_for.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/join/join.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/iterator>
#include <cuda/std/array>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// Sort key of row r: its group label, or `groups` (after every group) for a
// NULL value, which the fold skips.
struct SortKey final {
  std::int32_t const* labels;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  std::int32_t groups;
  std::int32_t* keys;
  std::int32_t* positions;
  __device__ void operator()(std::int32_t row) const {
    auto const valid = mask == nullptr || ::cudf::bit_is_set(mask, offset + row);
    keys[row] = valid ? labels[row] : groups;
    positions[row] = row;
  }
};

// One thread per group segment of the sorted rows: the thread at the first
// row of a group walks that group's rows in order through the transition,
// starting from the group's carried state.
__global__ void fold_segments(std::int32_t const* keys, std::int32_t const* positions,
                              double const* values, std::int64_t rows, std::int32_t groups,
                              double* counts, double* sums, double* sum_squares,
                              std::uint32_t* overflow) {
  auto const start = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (start >= rows) return;
  auto const group = keys[start];
  if (group < 0 || group >= groups) return;
  if (start != 0 && keys[start - 1] == group) return;
  auto count = counts[group];
  auto sum = sums[group];
  auto sum_of_squares = sum_squares[group];
  bool overflowed = false;
  for (auto i = start; i < rows && keys[i] == group; ++i) {
    overflowed |= postgres_float8_accum(count, sum, sum_of_squares, values[positions[i]]);
  }
  counts[group] = count;
  sums[group] = sum;
  sum_squares[group] = sum_of_squares;
  if (overflowed) atomicOr(overflow, 1u);
}

struct MarkLevel final {
  ::cudf::size_type const* rows;
  ::cudf::size_type first;
  std::int32_t* ids;
  __device__ void operator()(std::int32_t i) const {
    if (rows[i] != ::cudf::JoinNoMatch) ids[i] = first + rows[i];
  }
};

struct IsNew final {
  std::int32_t const* ids;
  __device__ std::int32_t operator()(std::int32_t i) const { return ids[i] < 0 ? 1 : 0; }
};

struct NumberNew final {
  std::int32_t const* ranks;
  std::int32_t count;
  std::int32_t groups;
  std::int32_t* ids;
  std::int32_t* positions;
  std::int32_t* total;
  __device__ void operator()(std::int32_t i) const {
    auto const fresh = ids[i] < 0;
    if (fresh) {
      ids[i] = groups + ranks[i];
      positions[ranks[i]] = i;
    }
    if (i == count - 1) *total = ranks[i] + (fresh ? 1 : 0);
  }
};

// ::cudf::gather would take two passes and a NULL replacement for the new
// groups' initial state; this writes all three components in one.
struct GatherStates final {
  std::int32_t const* ids;
  std::int32_t groups;
  ::cuda::std::array<double const*, 3> states;
  ::cuda::std::array<double*, 3> scratch;
  __device__ void operator()(std::int32_t i) const {
    auto const id = ids[i];
    for (int c = 0; c < 3; ++c) scratch[c][i] = id < groups ? states[c][id] : 0.0;
  }
};

// ::cudf::scatter copies its target; the commit writes the carried state in
// place, allocating nothing.
struct WriteStates final {
  std::int32_t const* ids;
  ::cuda::std::array<double const*, 3> scratch;
  ::cuda::std::array<double*, 3> states;
  __device__ void operator()(std::int32_t i) const {
    auto const id = ids[i];
    for (int c = 0; c < 3; ++c) states[c][id] = scratch[c][i];
  }
};

struct Average final {
  double const* counts;
  double const* sums;
  double* averages;
  bool* valid;
  __device__ void operator()(std::int32_t group) const {
    auto const count = counts[group];
    valid[group] = count != 0.0;
    averages[group] = count != 0.0 ? postgres_float8_average(count, sums[group]) : 0.0;
  }
};

}

bool fold_ordered_float8(::cudf::column_view labels, ::cudf::column_view values,
                         ::cudf::mutable_column_view counts, ::cudf::mutable_column_view sums,
                         ::cudf::mutable_column_view sum_squares, ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr) {
  auto const rows = labels.size();
  auto const groups = counts.size();
  if (values.size() != rows || sums.size() != groups || sum_squares.size() != groups ||
      labels.type().id() != ::cudf::type_id::INT32 ||
      values.type().id() != ::cudf::type_id::FLOAT64 || labels.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ordered Float8 fold layout");
  }
  if (rows == 0 || groups == 0) return false;
  auto const bytes = static_cast<std::size_t>(rows) * sizeof(std::int32_t);
  rmm::device_buffer keys{bytes, stream, mr};
  rmm::device_buffer positions{bytes, stream, mr};
  rmm::device_buffer sorted_keys{bytes, stream, mr};
  rmm::device_buffer sorted_positions{bytes, stream, mr};
  auto* key_data = static_cast<std::int32_t*>(keys.data());
  auto* position_data = static_cast<std::int32_t*>(positions.data());
  require_cuda(cub::DeviceFor::Bulk(rows,
                                    SortKey{labels.data<std::int32_t>(), values.null_mask(),
                                            values.offset(), groups, key_data, position_data},
                                    stream.get()),
               "ordered Float8 sort keys");
  // Radix sort is stable: rows of one group stay in frame order. Keys lie in
  // [0, groups], so only their significant bits are sorted.
  int end_bit = 1;
  while (end_bit < 31 && (static_cast<std::int64_t>(groups) >> end_bit) != 0) ++end_bit;
  std::size_t scratch_bytes{};
  require_cuda(cub::DeviceRadixSort::SortPairs(
                   nullptr, scratch_bytes, key_data,
                   static_cast<std::int32_t*>(sorted_keys.data()), position_data,
                   static_cast<std::int32_t*>(sorted_positions.data()), rows, 0,
                   end_bit, stream.get()),
               "ordered Float8 sort size");
  rmm::device_buffer scratch{scratch_bytes, stream, mr};
  require_cuda(cub::DeviceRadixSort::SortPairs(
                   scratch.data(), scratch_bytes, key_data,
                   static_cast<std::int32_t*>(sorted_keys.data()), position_data,
                   static_cast<std::int32_t*>(sorted_positions.data()), rows, 0,
                   end_bit, stream.get()),
               "ordered Float8 sort");
  rmm::device_buffer overflow{sizeof(std::uint32_t), stream, mr};
  require_cuda(cudaMemsetAsync(overflow.data(), 0, overflow.size(), stream.get()),
               "ordered Float8 overflow flag");
  constexpr int kThreads = 256;
  auto const blocks = static_cast<unsigned>((static_cast<std::int64_t>(rows) + kThreads - 1) /
                                            kThreads);
  fold_segments<<<blocks, kThreads, 0, stream.get()>>>(
      static_cast<std::int32_t const*>(sorted_keys.data()),
      static_cast<std::int32_t const*>(sorted_positions.data()), values.data<double>(), rows,
      groups, counts.data<double>(), sums.data<double>(), sum_squares.data<double>(),
      static_cast<std::uint32_t*>(overflow.data()));
  require_cuda(cudaGetLastError(), "ordered Float8 fold");
  std::uint32_t host{};
  require_cuda(cudaMemcpyAsync(&host, overflow.data(), sizeof(host), cudaMemcpyDeviceToHost,
                               stream.get()),
               "ordered Float8 overflow read");
  require_cuda(cudaStreamSynchronize(stream.get()), "ordered Float8 fold complete");
  return host != 0;
}

void mark_level_ids(::cudf::size_type const* rows, ::cudf::size_type first, std::int32_t* ids,
                    ::cudf::size_type count, ::cuda::stream_ref stream) {
  if (count == 0) return;
  require_cuda(cub::DeviceFor::Bulk(count, MarkLevel{rows, first, ids}, stream.get()),
               "ordered aggregate level ids");
}

::cudf::size_type number_new_groups(std::int32_t* ids, ::cudf::size_type count,
                                  ::cudf::size_type groups, std::int32_t* positions,
                                  ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (count == 0) return 0;
  rmm::device_buffer ranks{static_cast<std::size_t>(count) * sizeof(std::int32_t), stream, mr};
  rmm::device_buffer total{sizeof(std::int32_t), stream, mr};
  auto* rank_data = static_cast<std::int32_t*>(ranks.data());
  auto const flags =
      ::cuda::transform_iterator{::cuda::counting_iterator<std::int32_t>{0}, IsNew{ids}};
  std::size_t scratch_bytes{};
  require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, scratch_bytes, flags, rank_data, count,
                                             stream.get()),
               "ordered aggregate new group scan size");
  rmm::device_buffer scratch{scratch_bytes, stream, mr};
  require_cuda(cub::DeviceScan::ExclusiveSum(scratch.data(), scratch_bytes, flags, rank_data,
                                             count, stream.get()),
               "ordered aggregate new group scan");
  require_cuda(cub::DeviceFor::Bulk(count,
                                    NumberNew{rank_data, count, groups, ids, positions,
                                              static_cast<std::int32_t*>(total.data())},
                                    stream.get()),
               "ordered aggregate new group ids");
  std::int32_t host{};
  require_cuda(cudaMemcpyAsync(&host, total.data(), sizeof(host), cudaMemcpyDeviceToHost,
                               stream.get()),
               "ordered aggregate new group count");
  require_cuda(cudaStreamSynchronize(stream.get()), "ordered aggregate new group count");
  return host;
}

void gather_ordered_states(std::int32_t const* ids, ::cudf::size_type count,
                           ::cudf::size_type groups, std::array<double const*, 3> states,
                           std::array<double*, 3> scratch, ::cuda::stream_ref stream) {
  if (count == 0) return;
  GatherStates const gather{
      ids, groups, {states[0], states[1], states[2]}, {scratch[0], scratch[1], scratch[2]}};
  require_cuda(cub::DeviceFor::Bulk(count, gather, stream.get()),
               "ordered aggregate scratch state");
}

void write_ordered_states(std::int32_t const* ids, ::cudf::size_type count,
                          std::array<double const*, 3> scratch, std::array<double*, 3> states,
                          ::cuda::stream_ref stream) {
  if (count == 0) return;
  WriteStates const write{
      ids, {scratch[0], scratch[1], scratch[2]}, {states[0], states[1], states[2]}};
  require_cuda(cub::DeviceFor::Bulk(count, write, stream.get()), "ordered aggregate state write");
}

std::unique_ptr<::cudf::column> ordered_float8_average(::cudf::column_view counts,
                                                     ::cudf::column_view sums,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr) {
  auto const groups = counts.size();
  auto averages = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::FLOAT64}, groups,
                                                ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (groups == 0) return averages;
  auto valid = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::BOOL8}, groups,
                                             ::cudf::mask_state::UNALLOCATED, stream, mr);
  require_cuda(cub::DeviceFor::Bulk(groups,
                                    Average{counts.data<double>(), sums.data<double>(),
                                            averages->mutable_view().data<double>(),
                                            valid->mutable_view().data<bool>()},
                                    stream.get()),
               "ordered Float8 average");
  auto [mask, nulls] = ::cudf::bools_to_mask(valid->view(), stream, mr);
  if (nulls != 0) averages->set_null_mask(std::move(*mask), nulls);
  return averages;
}

}
