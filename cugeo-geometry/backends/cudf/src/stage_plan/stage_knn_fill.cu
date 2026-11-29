// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_knn_fill.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr int kBlock = 256;

struct Places final {
  std::int32_t begin;
  std::int64_t fill_k;
  std::int64_t earlier;
  std::int32_t const* queries;
  std::int32_t const* targets;
  double const* distances;
  std::int32_t cursor;
  std::int32_t const* earlier_targets;
  std::int32_t const* absent;
  std::int32_t absent_rows;
  std::int32_t const* present;
  std::int32_t present_rows;
};

// The first of `values[0, n)` (ascending) not below `x`.
__device__ std::int32_t lower_bound(std::int32_t const* values, std::int32_t n, std::int32_t x) {
  std::int32_t low = 0;
  while (low < n) {
    auto const mid = low + (n - low) / 2;
    if (values[mid] < x) {
      low = mid + 1;
    } else {
      n = mid;
    }
  }
  return low;
}

// A cursor target's sort key: its query in the high word, its rank in
// `present` in the low word (kAbsentRank when it is not there), so one
// radix sort groups the targets by query in ascending rank.
constexpr std::uint32_t kAbsentRank = 0xFFFFFFFFu;

__device__ std::uint64_t pair_key(std::int32_t query, std::uint32_t rank) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(query)) << 32) | rank;
}

// The first of `keys[0, n)` (ascending) not below `x`.
__device__ std::int64_t lower_key(std::uint64_t const* keys, std::int64_t n, std::uint64_t x) {
  std::int64_t low = 0;
  while (low < n) {
    auto const mid = low + (n - low) / 2;
    if (keys[mid] < x) {
      low = mid + 1;
    } else {
      n = mid;
    }
  }
  return low;
}

__global__ void __launch_bounds__(kBlock)
    pair_keys_kernel(Places const p, std::uint64_t* keys) {
  auto const i = static_cast<std::int64_t>(blockIdx.x) * kBlock + threadIdx.x;
  if (i >= p.earlier + p.cursor) return;
  auto const early = i < p.earlier;
  auto const target = early ? p.earlier_targets[i] : p.targets[i - p.earlier];
  auto const query = early ? p.begin : p.queries[i - p.earlier];
  auto const rank = lower_bound(p.present, p.present_rows, target);
  keys[i] = pair_key(query, rank < p.present_rows && p.present[rank] == target
                                ? static_cast<std::uint32_t>(rank)
                                : kAbsentRank);
}

// The rank in `present` of the `g`-th present target (from 0) that is none
// of query q's cursor targets, whose ranks ascend in `ranks[0, n)`. With
// distinct ranks s_0 < s_1 < ..., s_i - i is nondecreasing and counts the
// unpaired ranks below s_i, so the answer is g plus the number of i with
// s_i - i <= g: one binary search.
__device__ std::int32_t unpaired(std::uint64_t const* ranks, std::int64_t n, std::int64_t g) {
  std::int64_t low = 0;
  while (low < n) {
    auto const mid = low + (n - low) / 2;
    if (static_cast<std::int64_t>(ranks[mid] & 0xFFFFFFFFu) - mid <= g) {
      low = mid + 1;
    } else {
      n = mid;
    }
  }
  return static_cast<std::int32_t>(g + low);
}

// One row per thread; every lane of each block reaches the ballot, so each
// warp writes its validity word whole.
__global__ void __launch_bounds__(kBlock)
    ranked_rows_kernel(Places const p, std::uint64_t const* paired, std::int64_t const first,
                       std::int32_t const count, std::int32_t* out_queries,
                       std::int32_t* out_targets, double* out_distances,
                       ::cudf::bitmask_type* mask) {
  auto const row = static_cast<std::int64_t>(blockIdx.x) * kBlock + threadIdx.x;
  bool valid = false;
  if (row < count) {
    auto const place = first + row + p.earlier;
    auto const q = p.begin + static_cast<std::int32_t>(place / p.fill_k);
    auto const slot = place % p.fill_k;
    auto const low = lower_bound(p.queries, p.cursor, q);
    auto const high = lower_bound(p.queries, p.cursor, q + 1);
    auto const earlier = q == p.begin ? p.earlier : std::int64_t{0};
    auto const cursor = earlier + (high - low);
    std::int32_t target{};
    double distance{};
    if (slot < cursor) {
      auto const at = low + static_cast<std::int32_t>(slot - earlier);
      target = p.targets[at];
      distance = p.distances[at];
      valid = true;
    } else if (slot - cursor < p.absent_rows) {
      target = p.absent[slot - cursor];
    } else {
      auto const from = lower_key(paired, p.earlier + p.cursor, pair_key(q, 0));
      auto const to = lower_key(paired, p.earlier + p.cursor, pair_key(q + 1, 0));
      target = p.present[unpaired(paired + from, to - from, slot - cursor - p.absent_rows)];
    }
    out_queries[row] = q;
    out_targets[row] = target;
    out_distances[row] = distance;
  }
  auto const ballot = __ballot_sync(0xffffffffu, valid);
  if (mask != nullptr && (threadIdx.x & 31u) == 0 && row < count) mask[row / 32] = ballot;
}

void require_rows(RankedRows const& rows) {
  auto const int32 = ::cudf::type_id::INT32;
  auto const typed = [](::cudf::column_view const& column, ::cudf::type_id type) {
    return column.type().id() == type && !column.has_nulls();
  };
  if (!typed(rows.queries, int32) || !typed(rows.targets, int32) ||
      !typed(rows.distances, ::cudf::type_id::FLOAT64) || !typed(rows.earlier_targets, int32) ||
      !typed(rows.absent_targets, int32) || !typed(rows.present_targets, int32) ||
      rows.targets.size() != rows.queries.size() ||
      rows.distances.size() != rows.queries.size() ||
      rows.earlier_targets.size() != rows.earlier || rows.fill_k < 1 || rows.earlier < 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN ranked rows");
  }
}

Places places(RankedRows const& rows) {
  return Places{rows.begin,
                rows.fill_k,
                rows.earlier,
                rows.queries.data<std::int32_t>(),
                rows.targets.data<std::int32_t>(),
                rows.distances.data<double>(),
                rows.queries.size(),
                rows.earlier_targets.data<std::int32_t>(),
                rows.absent_targets.data<std::int32_t>(),
                rows.absent_targets.size(),
                rows.present_targets.data<std::int32_t>(),
                rows.present_targets.size()};
}

}

rmm::device_uvector<std::uint64_t> paired_ranks(RankedRows const& rows, ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr) {
  require_rows(rows);
  auto const n = static_cast<std::size_t>(rows.earlier) +
                 static_cast<std::size_t>(rows.queries.size());
  rmm::device_uvector<std::uint64_t> sorted(n, stream, mr);
  if (n == 0) return sorted;
  rmm::device_uvector<std::uint64_t> keys(n, stream, mr);
  pair_keys_kernel<<<static_cast<unsigned>((n + kBlock - 1) / kBlock), kBlock, 0,
                     stream.get()>>>(places(rows), keys.data());
  require_cuda(cudaGetLastError(), "KNN paired ranks kernel launch");
  std::size_t bytes{};
  require_cuda(cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys.data(), sorted.data(), n, 0,
                                              64, stream.get()),
               "KNN paired ranks sort");
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(cub::DeviceRadixSort::SortKeys(scratch.data(), bytes, keys.data(), sorted.data(),
                                              n, 0, 64, stream.get()),
               "KNN paired ranks sort");
  return sorted;
}

std::unique_ptr<::cudf::table> ranked_rows(RankedRows const& rows,
                                         rmm::device_uvector<std::uint64_t> const& paired,
                                         std::int64_t first, ::cudf::size_type count,
                                         ::cudf::size_type cursor_rows, ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr) {
  auto const int32 = ::cudf::type_id::INT32;
  require_rows(rows);
  if (first < 0 || count < 0 || cursor_rows < 0 || cursor_rows > count ||
      paired.size() != static_cast<std::size_t>(rows.earlier) +
                           static_cast<std::size_t>(rows.queries.size())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN ranked rows");
  }
  auto const size = static_cast<std::size_t>(count);
  rmm::device_buffer queries(size * sizeof(std::int32_t), stream, mr);
  rmm::device_buffer targets(size * sizeof(std::int32_t), stream, mr);
  rmm::device_buffer distances(size * sizeof(double), stream, mr);
  auto const nulls = count - cursor_rows;
  rmm::device_buffer mask(nulls == 0 ? 0 : ::cudf::bitmask_allocation_size_bytes(count), stream,
                          mr);
  if (count != 0) {
    auto const blocks = static_cast<unsigned>((size + kBlock - 1) / kBlock);
    ranked_rows_kernel<<<blocks, kBlock, 0, stream.get()>>>(
        places(rows), paired.data(), first, count, static_cast<std::int32_t*>(queries.data()),
        static_cast<std::int32_t*>(targets.data()), static_cast<double*>(distances.data()),
        nulls == 0 ? nullptr : static_cast<::cudf::bitmask_type*>(mask.data()));
    require_cuda(cudaGetLastError(), "KNN ranked rows kernel launch");
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::make_unique<::cudf::column>(::cudf::data_type{int32}, count,
                                                   std::move(queries), rmm::device_buffer{}, 0));
  columns.push_back(std::make_unique<::cudf::column>(::cudf::data_type{int32}, count,
                                                   std::move(targets), rmm::device_buffer{}, 0));
  columns.push_back(std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::FLOAT64}, count,
                                                   std::move(distances), std::move(mask), nulls));
  return std::make_unique<::cudf::table>(std::move(columns));
}

}
