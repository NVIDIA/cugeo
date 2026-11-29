// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_join_rows.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/std/algorithm>
#include <cuda/std/cmath>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// One host readback of N adjacent device words.
template <std::size_t N = 1, typename T>
std::array<T, N> download(T const* values, cudaStream_t stream, char const* subject) {
  std::array<T, N> host{};
  require_cuda(
      cudaMemcpyAsync(host.data(), values, sizeof(host), cudaMemcpyDeviceToHost, stream),
      subject);
  require_cuda(cudaStreamSynchronize(stream), subject);
  return host;
}

std::unique_ptr<::cudf::column> int32_column(std::int64_t rows, ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr) {
  return ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},
                                   static_cast<::cudf::size_type>(rows),
                                   ::cudf::mask_state::UNALLOCATED, stream, mr);
}

// Runs a CUB algorithm twice: once to size its scratch, once to run it.
template <typename Call>
void cub_call(Call const& call, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
              char const* subject) {
  std::size_t bytes{};
  require_cuda(call(nullptr, bytes), subject);
  rmm::device_buffer scratch(bytes, stream, mr);
  require_cuda(call(scratch.data(), bytes), subject);
}

// Normalizes row i's coordinates in place and reports whether they are
// finite: the by-product of the reduction's one read of each row.
struct PointKey final {
  double* x;
  double* y;
  ::cudf::bitmask_type const* x_valid;
  ::cudf::bitmask_type const* y_valid;
  __device__ bool operator()(::cudf::size_type i) const {
    if ((x_valid != nullptr && !::cudf::bit_is_set(x_valid, i)) ||
        (y_valid != nullptr && !::cudf::bit_is_set(y_valid, i))) {
      return true;
    }
    auto const a = x[i] + 0.0;
    auto const b = y[i] + 0.0;
    x[i] = a;
    y[i] = b;
    return ::cuda::std::isfinite(a) && ::cuda::std::isfinite(b);
  }
};

struct Iota final {
  std::int32_t* out;
  __device__ void operator()(std::int32_t i) const { out[i] = i; }
};

struct Widen final {
  std::int32_t const* in;
  std::uint64_t* out;
  __device__ void operator()(std::int32_t i) const {
    out[i] = static_cast<std::uint64_t>(in[i]);
  }
};

// Element i of a scan input of n + 1 entries: the count of item i, 0 at n
// (so the exclusive scan's last entry is the total).
struct MatchCount final {
  std::uint32_t const* counts;
  std::uint64_t n;
  __device__ std::int64_t operator()(std::uint64_t i) const {
    return i < n ? static_cast<std::int64_t>(counts[i]) : 0;
  }
};

struct GroupSize final {
  std::int32_t const* groups;
  std::int32_t const* offsets;
  std::int64_t n;
  __device__ std::int64_t operator()(std::int64_t i) const {
    if (i >= n) return 0;
    auto const g = groups[i];
    return static_cast<std::int64_t>(offsets[g + 1] - offsets[g]);
  }
};

// A Point with exactly one match: its pair sits at its scan offset.
struct SingleMatches final {
  std::uint32_t const* counts;
  std::uint64_t const* first_regions;
  std::int64_t const* at;
  std::int32_t first;
  std::int32_t* points;
  std::int32_t* regions;
  __device__ void operator()(std::uint64_t i) const {
    if (counts[i] != 1) return;
    points[at[i]] = first + static_cast<std::int32_t>(i);
    regions[at[i]] = static_cast<std::int32_t>(first_regions[i]);
  }
};

// Match e of the multi-match segments: segment j (Point multi_points[j]) owns
// [multi_offsets[j], multi_offsets[j + 1]), as CheckSegment proved.
struct MultiMatches final {
  std::uint64_t const* multi_points;
  std::uint64_t const* multi_offsets;
  std::uint64_t const* multi_regions;
  std::uint64_t segments;
  std::int64_t const* at;
  std::int32_t first;
  std::int32_t* points;
  std::int32_t* regions;
  __device__ void operator()(std::uint64_t e) const {
    auto const* end = multi_offsets + segments + 1;
    auto const j = static_cast<std::uint64_t>(::cuda::std::upper_bound(multi_offsets, end, e) -
                                              multi_offsets) -
                   1;
    auto const i = multi_points[j];
    auto const out = at[i] + static_cast<std::int64_t>(e - multi_offsets[j]);
    points[out] = first + static_cast<std::int32_t>(i);
    regions[out] = static_cast<std::int32_t>(multi_regions[e]);
  }
};

// Flags segment j of the multi-match segments unless it starts where segment
// j - 1 ends (segment 0 at 0), segment segments - 1 ends at `matches`, and it
// holds its Point's count of matches, at least two. Every segment well formed
// makes the offsets strictly ascending from 0 to `matches`, so each match lies
// in exactly one segment and within its Point's pairs.
struct CheckSegment final {
  std::uint32_t const* counts;
  std::uint64_t const* multi_points;
  std::uint64_t const* multi_offsets;
  std::uint64_t segments;
  std::uint64_t matches;
  std::uint64_t points_count;
  std::uint64_t* malformed;
  __device__ void operator()(std::uint64_t j) const {
    auto const begin = multi_offsets[j];
    auto const end = multi_offsets[j + 1];
    auto const i = multi_points[j];
    if ((j == 0 && begin != 0) || (j + 1 == segments && end != matches) || end < begin ||
        i >= points_count || end - begin != counts[i] || end - begin < 2) {
      *malformed = 1;
    }
  }
};

// The pairs expand_groups makes of classified Point i's matches: its count
// times the size of its group, first + i. Below 2^63: a count and a group size
// are each below 2^32.
struct ExpandedCount final {
  std::uint32_t const* counts;
  std::int32_t const* offsets;
  std::uint64_t first;
  __device__ std::uint64_t operator()(std::uint64_t i) const {
    auto const g = first + i;
    return static_cast<std::uint64_t>(counts[i]) *
           static_cast<std::uint64_t>(offsets[g + 1] - offsets[g]);
  }
};

// Associative over non-negative terms: min(a + b, UINT64_MAX).
struct SaturatingSum final {
  __device__ std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const {
    return a > ::cuda::std::numeric_limits<std::uint64_t>::max() - b
               ? ::cuda::std::numeric_limits<std::uint64_t>::max()
               : a + b;
  }
};

struct ExpandGroups final {
  std::int64_t const* at;  // exclusive scan of the group sizes, n + 1 entries
  std::int64_t n;
  std::int32_t const* groups;
  std::int32_t const* regions;
  std::int32_t const* frame_rows;
  std::int32_t const* offsets;
  std::int32_t* out_points;
  std::int32_t* out_regions;
  __device__ void operator()(std::int64_t k) const {
    auto const p = (::cuda::std::upper_bound(at, at + n + 1, k) - at) - 1;
    auto const g = groups[p];
    out_points[k] = frame_rows[offsets[g] + static_cast<std::int32_t>(k - at[p])];
    out_regions[k] = regions[p];
  }
};

// Key of pair i: (Point geometry row << 32) | region geometry row.
template <typename Row>
struct PairKey final {
  std::int32_t const* points;
  std::int32_t const* regions;
  Row const* rows;  // null: Point row = offset + position
  std::uint64_t offset;
  std::int64_t* out;
  __device__ void operator()(std::int32_t i) const {
    auto const position = points[i];
    auto const row = rows != nullptr ? static_cast<std::uint64_t>(rows[position])
                                     : offset + static_cast<std::uint64_t>(position);
    out[i] = static_cast<std::int64_t>((row << 32) |
                                       static_cast<std::uint32_t>(regions[i]));
  }
};

struct HighWord final {
  std::int64_t const* keys;
  std::uint64_t* out;
  __device__ void operator()(std::int32_t i) const {
    out[i] = static_cast<std::uint64_t>(keys[i]) >> 32;
  }
};

// The position of `key` in `set` (ascending), or `count` when absent.
__device__ inline std::int64_t find_key(std::int64_t const* set, std::int64_t count,
                                        std::int64_t key) {
  auto const* at = ::cuda::std::lower_bound(set, set + count, key);
  return at != set + count && *at == key ? at - set : count;
}

struct MarkKey final {
  std::int32_t const* points;
  std::int32_t const* regions;
  std::uint64_t const* rows;
  std::int64_t const* set;
  std::int64_t count;
  bool* flags;
  __device__ void operator()(std::int32_t i) const {
    auto const key = static_cast<std::int64_t>(
        (rows[points[i]] << 32) | static_cast<std::uint32_t>(regions[i]));
    auto const at = find_key(set, count, key);
    // Every writer stores the same value.
    if (at != count) flags[at] = true;
  }
};

struct FlaggedKey final {
  std::int64_t const* set;
  std::int64_t count;
  bool const* flags;
  std::int64_t const* probe;
  bool* out;
  __device__ void operator()(std::int32_t i) const {
    auto const at = find_key(set, count, probe[i]);
    out[i] = at != count && flags[at];
  }
};

}

PointGroups group_point_rows(::cudf::column_view geometry_rows, ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr) {
  if (geometry_rows.type().id() != ::cudf::type_id::INT32 || geometry_rows.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join Point rows");
  }
  auto const raw = stream.get();
  auto const n = geometry_rows.size();
  PointGroups result;
  result.frame_rows = int32_column(n, stream, mr);
  auto sorted_keys = int32_column(n, stream, mr);
  auto unique = int32_column(n, stream, mr);
  // Zeroed, so the counts past the last group read zero: their maximum and
  // the exclusive scan ending in the total need no host group count.
  auto counts = int32_column(static_cast<std::int64_t>(n) + 1, stream, mr);
  auto* counts_out = counts->mutable_view().data<std::int32_t>();
  require_cuda(
      cudaMemsetAsync(counts_out, 0, (static_cast<std::size_t>(n) + 1) * sizeof(std::int32_t), raw),
      "clear spatial join Point groups");
  std::int32_t groups{};
  if (n != 0) {
    // The group count, then the largest group: one readback.
    rmm::device_buffer words(2 * sizeof(std::int32_t), stream, mr);
    auto* runs = static_cast<std::int32_t*>(words.data());
    auto* largest = runs + 1;
    auto positions = int32_column(n, stream, mr);
    auto* iota = positions->mutable_view().data<std::int32_t>();
    require_cuda(cub::DeviceFor::Bulk(n, Iota{iota}, raw), "number spatial join Points");
    auto const* keys = geometry_rows.data<std::int32_t>();
    auto* keys_out = sorted_keys->mutable_view().data<std::int32_t>();
    auto* rows_out = result.frame_rows->mutable_view().data<std::int32_t>();
    // Stable, so each group's frame rows stay ascending.
    cub_call(
        [&](void* scratch, std::size_t& bytes) {
          return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, keys_out, iota, rows_out,
                                                 n, 0, 31, raw);
        },
        stream, mr, "sort spatial join Points");
    auto* unique_out = unique->mutable_view().data<std::int32_t>();
    cub_call(
        [&](void* scratch, std::size_t& bytes) {
          return cub::DeviceRunLengthEncode::Encode(scratch, bytes, keys_out, unique_out,
                                                    counts_out, runs, n, raw);
        },
        stream, mr, "group spatial join Points");
    cub_call(
        [&](void* scratch, std::size_t& bytes) {
          return cub::DeviceReduce::Max(scratch, bytes, counts_out, largest, n, raw);
        },
        stream, mr, "size spatial join Point groups");
    auto const host = download<2>(runs, raw, "count spatial join Point groups");
    groups = host[0];
    result.multiplicity = static_cast<std::uint64_t>(host[1]);
  }
  result.offsets = int32_column(static_cast<std::int64_t>(groups) + 1, stream, mr);
  auto* offsets = result.offsets->mutable_view().data<std::int32_t>();
  cub_call(
      [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(scratch, bytes, counts_out, offsets, groups + 1,
                                             raw);
      },
      stream, mr, "offset spatial join Point groups");
  result.distinct = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, groups,
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (groups != 0) {
    require_cuda(cub::DeviceFor::Bulk(groups,
                                      Widen{unique->view().data<std::int32_t>(),
                                            result.distinct->mutable_view().data<std::uint64_t>()},
                                      raw),
                 "widen spatial join Point rows");
  }
  return result;
}

ClassificationOffsets classification_offsets(
    cugeo_geometry_cuda_cuda_point_region_classification_result_view const& view, PointGroups const* groups,
    std::uint64_t first, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const raw = stream.get();
  auto const n = view.point_count;
  if (view.multi_point_count == 0 && view.multi_match_count != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed spatial join classification");
  }
  ClassificationOffsets offsets{rmm::device_buffer((n + 1) * sizeof(std::int64_t), stream, mr),
                                0, std::nullopt};
  auto* at = static_cast<std::int64_t*>(offsets.at.data());
  auto const sizes =
      thrust::make_transform_iterator(thrust::make_counting_iterator<std::uint64_t>(0),
                                      MatchCount{view.match_counts, n});
  cub_call(
      [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(scratch, bytes, sizes, at, n + 1, raw);
      },
      stream, mr, "offset spatial join classifications");
  // The pair total, the expanded total and the segment check: one readback.
  constexpr int kTotal = 0;
  constexpr int kExpanded = 1;
  constexpr int kMalformed = 2;
  rmm::device_buffer block(3 * sizeof(std::uint64_t), stream, mr);
  auto* words = static_cast<std::uint64_t*>(block.data());
  require_cuda(cudaMemsetAsync(words, 0, 3 * sizeof(std::uint64_t), raw),
               "clear spatial join classification check");
  require_cuda(cudaMemcpyAsync(words + kTotal, at + n, sizeof(std::uint64_t),
                               cudaMemcpyDeviceToDevice, raw),
               "count spatial join classifications");
  if (view.multi_point_count != 0) {
    require_cuda(cub::DeviceFor::Bulk(view.multi_point_count,
                                      CheckSegment{view.match_counts, view.multi_points,
                                                   view.multi_offsets, view.multi_point_count,
                                                   view.multi_match_count, n,
                                                   words + kMalformed},
                                      raw),
                 "check spatial join classifications");
  }
  if (groups != nullptr && n != 0) {
    auto const expanded = thrust::make_transform_iterator(
        thrust::make_counting_iterator<std::uint64_t>(0),
        ExpandedCount{view.match_counts, groups->offsets->view().data<std::int32_t>(), first});
    cub_call(
        [&](void* scratch, std::size_t& bytes) {
          return cub::DeviceReduce::Reduce(scratch, bytes, expanded, words + kExpanded, n,
                                           SaturatingSum{}, std::uint64_t{0}, raw);
        },
        stream, mr, "size spatial join Point expansion");
  }
  auto const host = download<3>(words, raw, "count spatial join classifications");
  if (host[kMalformed] != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed spatial join classification");
  }
  offsets.total = static_cast<std::int64_t>(host[kTotal]);
  if (groups != nullptr) offsets.expanded = host[kExpanded];
  return offsets;
}

RowPairs classification_pairs(cugeo_geometry_cuda_cuda_point_region_classification_result_view const& view,
                              ClassificationOffsets const& offsets, std::int32_t first,
                              ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const raw = stream.get();
  auto const n = view.point_count;
  auto const* at = static_cast<std::int64_t const*>(offsets.at.data());
  auto const total = offsets.total;
  if (offsets.at.size() != (n + 1) * sizeof(std::int64_t)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join classification offsets");
  }
  if (total < 0 || total > std::numeric_limits<::cudf::size_type>::max()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "spatial join classification exceeds a column");
  }
  RowPairs pairs{int32_column(total, stream, mr), int32_column(total, stream, mr),
                 offsets.expanded};
  if (total == 0) return pairs;
  auto* points = pairs.points->mutable_view().data<std::int32_t>();
  auto* regions = pairs.regions->mutable_view().data<std::int32_t>();
  require_cuda(cub::DeviceFor::Bulk(n,
                                    SingleMatches{view.match_counts, view.first_regions, at,
                                                  first, points, regions},
                                    raw),
               "place single spatial join classifications");
  if (view.multi_match_count != 0) {
    require_cuda(cub::DeviceFor::Bulk(view.multi_match_count,
                                      MultiMatches{view.multi_points, view.multi_offsets,
                                                   view.multi_regions, view.multi_point_count,
                                                   at, first, points, regions},
                                      raw),
                 "place multiple spatial join classifications");
  }
  return pairs;
}

RowPairs expand_groups(RowPairs const& pairs, PointGroups const& grouping,
                       ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const raw = stream.get();
  auto const groups = pairs.points->view();
  auto const n = static_cast<std::int64_t>(groups.size());
  rmm::device_buffer at_buffer((n + 1) * sizeof(std::int64_t), stream, mr);
  auto* at = static_cast<std::int64_t*>(at_buffer.data());
  auto const* offsets = grouping.offsets->view().data<std::int32_t>();
  auto const sizes =
      thrust::make_transform_iterator(thrust::make_counting_iterator<std::int64_t>(0),
                                      GroupSize{groups.data<std::int32_t>(), offsets, n});
  cub_call(
      [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(scratch, bytes, sizes, at, n + 1, raw);
      },
      stream, mr, "offset spatial join Point expansion");
  auto const total = pairs.expanded.has_value()
                         ? *pairs.expanded
                         : static_cast<std::uint64_t>(
                               download(at + n, raw, "size spatial join Point expansion")[0]);
  if (total > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "spatial join Point expansion exceeds a column");
  }
  auto const rows = static_cast<std::int64_t>(total);
  RowPairs expanded{int32_column(rows, stream, mr), int32_column(rows, stream, mr),
                    std::nullopt};
  if (rows == 0) return expanded;
  require_cuda(
      cub::DeviceFor::Bulk(rows,
                           ExpandGroups{at, n, groups.data<std::int32_t>(),
                                        pairs.regions->view().data<std::int32_t>(),
                                        grouping.frame_rows->view().data<std::int32_t>(), offsets,
                                        expanded.points->mutable_view().data<std::int32_t>(),
                                        expanded.regions->mutable_view().data<std::int32_t>()},
                           raw),
      "expand spatial join Points");
  return expanded;
}

std::unique_ptr<::cudf::column> pair_keys(::cudf::column_view points, ::cudf::column_view regions,
                                        ::cudf::column_view const* rows, std::uint64_t offset,
                                        ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr) {
  auto const n = points.size();
  if (points.type().id() != ::cudf::type_id::INT32 ||
      regions.type().id() != ::cudf::type_id::INT32 || regions.size() != n ||
      points.has_nulls() || regions.has_nulls() ||
      (rows != nullptr && rows->type().id() != ::cudf::type_id::INT32 &&
       rows->type().id() != ::cudf::type_id::UINT64)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join pair keys");
  }
  auto keys = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, n,
                                        ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (n == 0) return keys;
  auto* out = keys->mutable_view().data<std::int64_t>();
  auto const raw = stream.get();
  cudaError_t status{};
  if (rows != nullptr && rows->type().id() == ::cudf::type_id::UINT64) {
    status = cub::DeviceFor::Bulk(
        n, PairKey<std::uint64_t>{points.data<std::int32_t>(), regions.data<std::int32_t>(),
                                  rows->data<std::uint64_t>(), 0, out},
        raw);
  } else {
    status = cub::DeviceFor::Bulk(
        n, PairKey<std::int32_t>{points.data<std::int32_t>(), regions.data<std::int32_t>(),
                                 rows != nullptr ? rows->data<std::int32_t>() : nullptr, offset,
                                 out},
        raw);
  }
  require_cuda(status, "key spatial join pairs");
  return keys;
}

KeySet key_set(::cudf::column_view keys, ::cuda::stream_ref stream,
               rmm::device_async_resource_ref mr) {
  auto const n = keys.size();
  if (keys.type().id() != ::cudf::type_id::INT64 || keys.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join pair key set");
  }
  auto const raw = stream.get();
  auto sorted = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, n,
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto unique = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, n,
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  rmm::device_buffer word(sizeof(std::int32_t), stream, mr);
  auto* selected = static_cast<std::int32_t*>(word.data());
  std::int32_t distinct{};
  if (n != 0) {
    auto const* in = keys.data<std::int64_t>();
    auto* out = sorted->mutable_view().data<std::int64_t>();
    cub_call(
        [&](void* scratch, std::size_t& bytes) {
          return cub::DeviceRadixSort::SortKeys(scratch, bytes, in, out, n, 0, 64, raw);
        },
        stream, mr, "sort spatial join pair keys");
    auto* unique_out = unique->mutable_view().data<std::int64_t>();
    cub_call(
        [&](void* scratch, std::size_t& bytes) {
          return cub::DeviceSelect::Unique(scratch, bytes, out, unique_out, selected, n, raw);
        },
        stream, mr, "deduplicate spatial join pair keys");
    distinct = download(selected, raw, "count spatial join pair keys")[0];
  }
  sorted.reset();
  KeySet set;
  set.keys = std::make_unique<::cudf::column>(
      ::cudf::slice(unique->view(), {0, distinct}).front(), stream, mr);
  unique.reset();
  auto words = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, distinct,
                                         ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto points = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, distinct,
                                          ::cudf::mask_state::UNALLOCATED, stream, mr);
  std::int32_t point_count{};
  if (distinct != 0) {
    auto* high = words->mutable_view().data<std::uint64_t>();
    require_cuda(cub::DeviceFor::Bulk(distinct,
                                      HighWord{set.keys->view().data<std::int64_t>(), high}, raw),
                 "split spatial join pair keys");
    auto* points_out = points->mutable_view().data<std::uint64_t>();
    cub_call(
        [&](void* scratch, std::size_t& bytes) {
          return cub::DeviceSelect::Unique(scratch, bytes, high, points_out, selected, distinct,
                                           raw);
        },
        stream, mr, "deduplicate spatial join pair Points");
    point_count = download(selected, raw, "count spatial join pair Points")[0];
  }
  set.points = std::make_unique<::cudf::column>(
      ::cudf::slice(points->view(), {0, point_count}).front(), stream, mr);
  return set;
}

void mark_keys(::cudf::column_view points, ::cudf::column_view regions, ::cudf::column_view rows,
               ::cudf::column_view set, ::cudf::mutable_column_view flags, ::cuda::stream_ref stream) {
  auto const n = points.size();
  if (points.type().id() != ::cudf::type_id::INT32 ||
      regions.type().id() != ::cudf::type_id::INT32 || regions.size() != n ||
      rows.type().id() != ::cudf::type_id::UINT64 || set.type().id() != ::cudf::type_id::INT64 ||
      flags.type().id() != ::cudf::type_id::BOOL8 || flags.size() != set.size() ||
      points.has_nulls() || regions.has_nulls() || rows.has_nulls() || set.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join pair key marks");
  }
  if (n == 0 || set.size() == 0) return;
  require_cuda(cub::DeviceFor::Bulk(n,
                                    MarkKey{points.data<std::int32_t>(),
                                            regions.data<std::int32_t>(),
                                            rows.data<std::uint64_t>(), set.data<std::int64_t>(),
                                            set.size(), flags.data<bool>()},
                                    stream.get()),
               "mark spatial join pair keys");
}

std::unique_ptr<::cudf::column> flagged_keys(::cudf::column_view set, ::cudf::column_view flags,
                                           ::cudf::column_view probe, ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr) {
  if (set.type().id() != ::cudf::type_id::INT64 || probe.type().id() != ::cudf::type_id::INT64 ||
      flags.type().id() != ::cudf::type_id::BOOL8 || flags.size() != set.size() ||
      set.has_nulls() || probe.has_nulls() || flags.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join pair key probe");
  }
  auto const n = probe.size();
  auto mask = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, n,
                                        ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (n == 0) return mask;
  require_cuda(cub::DeviceFor::Bulk(n,
                                    FlaggedKey{set.data<std::int64_t>(), set.size(),
                                               flags.data<bool>(), probe.data<std::int64_t>(),
                                               mask->mutable_view().data<bool>()},
                                    stream.get()),
               "probe spatial join pair keys");
  return mask;
}

bool normalize_point_keys(::cudf::mutable_column_view x, ::cudf::mutable_column_view y,
                          ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const rows = x.size();
  if (rows == 0) return true;
  auto const keys = thrust::make_transform_iterator(
      thrust::counting_iterator<::cudf::size_type>{0},
      PointKey{x.data<double>(), y.data<double>(), x.null_mask(), y.null_mask()});
  rmm::device_buffer finite(sizeof(bool), stream, mr);
  auto* const out = static_cast<bool*>(finite.data());
  auto* const raw = stream.get();
  cub_call(
      [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceReduce::Reduce(scratch, bytes, keys, out, rows,
                                         ::cuda::std::logical_and<bool>{}, true, raw);
      },
      stream, mr, "normalize Point equality keys");
  return download(out, raw, "normalize Point equality keys")[0];
}


namespace {

// Lexicographic (x, y) order of two keys.
__device__ bool key_less(double ax, double ay, double bx, double by) {
  return ax < bx || (ax == bx && ay < by);
}

struct GatherKey {
  double const* values;
  ::cudf::size_type const* order;
  double* out;
  __device__ void operator()(::cudf::size_type i) const { out[i] = values[order[i]]; }
};

// The [first, end) range of probe key i among the sorted build keys.
struct EqualRange {
  double const* sorted_x;
  double const* sorted_y;
  ::cudf::size_type build_rows;
  double const* x;
  double const* y;
  ::cudf::size_type* first;
  std::int64_t* count;
  __device__ void operator()(::cudf::size_type i) const {
    auto const px = x[i];
    auto const py = y[i];
    ::cudf::size_type lo = 0;
    ::cudf::size_type hi = build_rows;
    while (lo < hi) {
      auto const mid = lo + (hi - lo) / 2;
      if (key_less(sorted_x[mid], sorted_y[mid], px, py)) lo = mid + 1; else hi = mid;
    }
    auto end = lo;
    hi = build_rows;
    while (end < hi) {
      auto const mid = end + (hi - end) / 2;
      if (key_less(px, py, sorted_x[mid], sorted_y[mid])) hi = mid; else end = mid + 1;
    }
    first[i] = lo;
    count[i] = end - lo;
  }
};

// Pair begin + j: the last probe row whose first pair is at or before it,
// and its match at that offset.
struct PairAt {
  std::int64_t const* starts;
  ::cudf::size_type probes;
  ::cudf::size_type const* first;
  ::cudf::size_type const* order;
  std::int64_t begin;
  ::cudf::size_type* probe_rows;
  ::cudf::size_type* build_rows;
  __device__ void operator()(::cudf::size_type j) const {
    auto const pair = begin + j;
    ::cudf::size_type lo = 0;
    ::cudf::size_type hi = probes - 1;
    while (lo < hi) {
      auto const mid = lo + (hi - lo + 1) / 2;
      if (starts[mid] <= pair) lo = mid; else hi = mid - 1;
    }
    probe_rows[j] = lo;
    build_rows[j] = order[first[lo] + static_cast<::cudf::size_type>(pair - starts[lo])];
  }
};

}

EqualPoints equal_points(::cudf::column_view probe_x, ::cudf::column_view probe_y,
                         ::cudf::column_view build_x, ::cudf::column_view build_y,
                         ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const probes = probe_x.size();
  auto const builds = build_x.size();
  auto* const raw = stream.get();
  char const* const subject = "match Point equality keys";
  // Build rows in (x, y) order: a stable sort by y, then a stable sort by x.
  rmm::device_uvector<::cudf::size_type> order(builds, stream, mr);
  rmm::device_uvector<::cudf::size_type> sorted_order(builds, stream, mr);
  rmm::device_uvector<double> keys(builds, stream, mr);
  rmm::device_uvector<double> sorted_keys(builds, stream, mr);
  require_cuda(cub::DeviceFor::Bulk(builds, Iota{sorted_order.data()}, raw), subject);
  cub_call(
      [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(scratch, bytes, build_y.data<double>(),
                                               sorted_keys.data(), sorted_order.data(),
                                               order.data(), builds, 0,
                                               static_cast<int>(sizeof(double) * 8), raw);
      },
      stream, mr, subject);
  require_cuda(cub::DeviceFor::Bulk(builds, GatherKey{build_x.data<double>(), order.data(), keys.data()},
                                    raw),
               subject);
  cub_call(
      [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys.data(), sorted_keys.data(),
                                               order.data(), sorted_order.data(), builds, 0,
                                               static_cast<int>(sizeof(double) * 8), raw);
      },
      stream, mr, subject);
  rmm::device_uvector<double> sorted_y(builds, stream, mr);
  require_cuda(cub::DeviceFor::Bulk(
                   builds, GatherKey{build_y.data<double>(), sorted_order.data(), sorted_y.data()},
                   raw),
               subject);
  EqualPoints matches{std::move(sorted_order), rmm::device_uvector<::cudf::size_type>(probes, stream, mr),
                      rmm::device_uvector<std::int64_t>(probes, stream, mr), 0};
  rmm::device_uvector<std::int64_t> counts(probes, stream, mr);
  require_cuda(cub::DeviceFor::Bulk(
                   probes, EqualRange{sorted_keys.data(), sorted_y.data(), builds,
                                      probe_x.data<double>(), probe_y.data<double>(),
                                      matches.first.data(), counts.data()},
                   raw),
               subject);
  cub_call(
      [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(scratch, bytes, counts.data(), matches.starts.data(),
                                             probes, raw);
      },
      stream, mr, subject);
  rmm::device_uvector<std::int64_t> last(2, stream, mr);
  require_cuda(cudaMemcpyAsync(last.data(), matches.starts.data() + probes - 1,
                               sizeof(std::int64_t), cudaMemcpyDeviceToDevice, raw),
               subject);
  require_cuda(cudaMemcpyAsync(last.data() + 1, counts.data() + probes - 1, sizeof(std::int64_t),
                               cudaMemcpyDeviceToDevice, raw),
               subject);
  auto const tail = download<2>(last.data(), raw, subject);
  matches.total = tail[0] + tail[1];
  return matches;
}

void equal_point_pairs(EqualPoints const& matches, std::int64_t begin,
                       ::cudf::mutable_column_view probe_rows,
                       ::cudf::mutable_column_view build_rows, ::cuda::stream_ref stream) {
  auto const count = probe_rows.size();
  if (count == 0) return;
  require_cuda(cub::DeviceFor::Bulk(
                   count,
                   PairAt{matches.starts.data(), static_cast<::cudf::size_type>(matches.starts.size()),
                          matches.first.data(), matches.build_order.data(), begin,
                          probe_rows.data<::cudf::size_type>(),
                          build_rows.data<::cudf::size_type>()},
                   stream.get()),
               "page Point equality pairs");
}

}
