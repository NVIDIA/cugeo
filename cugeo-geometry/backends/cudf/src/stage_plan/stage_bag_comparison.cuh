// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The comparison-count step of a REDUCE strategy over match bags
// (docs/implementation/consumer-demand-adr.md, "Strategies"): for one left
// key and one bag of keys, the number of bag members m for which the SQL
// comparison `left OP m` is TRUE, without materializing the pairs.
//
// - A bag is the run [offsets[b], offsets[b + 1]) of a nullable key column.
//   sort_bags() keeps each bag's valid members in ascending order and its
//   NULL members as a count (cub::DeviceSelect, cub::DeviceSegmentedReduce,
//   cub::DeviceScan, cub::DeviceSegmentedSort).
// - BagComparisonCount is a device functor (two binary searches with the
//   sequential policy) a pass composes with its source and terminal steps:
//   a transform over pairs, or the input of cub::DeviceReduce.
// - NULL rules, as SQL compares: `=`, `<>`, `<`, `<=`, `>` and `>=` count
//   only valid members against a valid left key and nothing against a NULL
//   one; IS DISTINCT FROM also counts the NULL members against a valid left
//   key and every valid member against a NULL one; IS NOT DISTINCT FROM
//   also counts the NULL members against a NULL left key.
// - Key types are integral (any key the caller maps to an integer order:
//   dates, timestamps, durations, fixed-point coefficients of one scale).
// - Counts are INT64. Every call runs on `stream` and allocates from `mr`;
//   a failed CUDA call raises through require_cuda (cuda_failure.hpp), so
//   exhaustion is rmm::out_of_memory (ALLOCATION_FAILED, retryable) and any
//   other error INTERNAL_FAILURE, each naming the step.

#include "cuda_failure.hpp"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cub/device/device_select.cuh>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <rmm/resource_ref.hpp>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/transform.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cugeo::geometry::cudf::detail::stage {

// The comparison `left OP member`.
enum class BagComparison : std::uint8_t {
  kEqual,
  kNotEqual,
  kLess,
  kLessEqual,
  kGreater,
  kGreaterEqual,
  kDistinct,     // IS DISTINCT FROM
  kNotDistinct,  // IS NOT DISTINCT FROM
};

// Bags with each bag's valid members sorted ascending: bag b holds
// keys[offsets[b], offsets[b + 1]) and nulls[b] NULL members.
template <typename T>
struct SortedBags final {
  rmm::device_uvector<T> keys;
  rmm::device_uvector<std::int64_t> offsets;  // bags + 1 entries
  rmm::device_uvector<std::int64_t> nulls;    // bags entries
};

// Whether row i of a column is valid: bit (offset + i) of a cudf null mask,
// every row when the mask is null.
struct RowValid final {
  std::uint32_t const* mask{};
  std::int64_t offset{};

  __host__ __device__ bool operator()(std::int64_t row) const {
    if (mask == nullptr) return true;
    auto const bit = static_cast<std::uint64_t>(offset + row);
    return ((mask[bit / 32] >> (bit % 32)) & 1u) != 0;
  }
};

template <typename T>
struct BagComparisonCount final {
  static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>, "integral bag keys");

  T const* keys{};
  std::int64_t const* offsets{};
  std::int64_t const* nulls{};
  BagComparison comparison{};

  __device__ std::int64_t operator()(std::int64_t bag, bool left_valid, T left) const {
    auto const* first = keys + offsets[bag];
    auto const* last = keys + offsets[bag + 1];
    auto const valid = static_cast<std::int64_t>(last - first);
    auto const null = nulls[bag];
    if (!left_valid) {
      if (comparison == BagComparison::kDistinct) return valid;
      if (comparison == BagComparison::kNotDistinct) return null;
      return 0;
    }
    // Members below `left`, and members not above it.
    auto const below = static_cast<std::int64_t>(thrust::lower_bound(thrust::seq, first, last, left) - first);
    auto const not_above = static_cast<std::int64_t>(thrust::upper_bound(thrust::seq, first, last, left) - first);
    auto const equal = not_above - below;
    switch (comparison) {
      case BagComparison::kEqual: return equal;
      case BagComparison::kNotEqual: return valid - equal;
      case BagComparison::kLess: return valid - not_above;
      case BagComparison::kLessEqual: return valid - below;
      case BagComparison::kGreater: return below;
      case BagComparison::kGreaterEqual: return not_above;
      case BagComparison::kDistinct: return valid - equal + null;
      case BagComparison::kNotDistinct: return equal;
    }
    return 0;
  }
};

namespace bag_comparison_detail {

struct ValidCount final {
  RowValid valid;
  __host__ __device__ std::int64_t operator()(std::int64_t row) const { return valid(row) ? 1 : 0; }
};

struct BagNulls final {
  std::int64_t const* offsets{};
  std::int64_t const* valid{};
  __device__ std::int64_t operator()(std::int64_t bag) const {
    return offsets[bag + 1] - offsets[bag] - valid[bag];
  }
};

template <typename T>
struct PairCount final {
  BagComparisonCount<T> count;
  std::int64_t const* bags{};
  T const* left{};
  RowValid left_valid;
  __device__ std::int64_t operator()(std::int64_t pair) const {
    return count(bags[pair], left_valid(pair), left[pair]);
  }
};

// Runs a CUB algorithm twice: for its temporary storage size, then for real.
template <typename Call>
void with_temporary(Call&& call, char const* step, rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr) {
  std::size_t bytes = 0;
  require_cuda(call(nullptr, bytes), step);
  rmm::device_buffer temporary(bytes, stream, mr);
  require_cuda(call(temporary.data(), bytes), step);
}

}

// The bags of `values` (rows [0, offsets[bags]), validity `mask` from bit
// `mask_offset`, a null mask for none) at `offsets` (bags + 1 device
// entries, ascending): each bag's valid members sorted, its NULL members
// counted.
template <typename T>
SortedBags<T> sort_bags(T const* values, std::uint32_t const* mask, std::int64_t mask_offset,
                        std::int64_t const* offsets, std::int64_t bags,
                        rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) {
  namespace d = bag_comparison_detail;
  std::int64_t members = 0;
  if (bags > 0) {
    require_cuda(cudaMemcpyAsync(&members, offsets + bags, sizeof members, cudaMemcpyDeviceToHost,
                                 stream.value()),
                 "bag member count");
    require_cuda(cudaStreamSynchronize(stream.value()), "bag member count");
  }
  RowValid const valid{mask, mask_offset};
  auto const flags = thrust::make_transform_iterator(thrust::counting_iterator<std::int64_t>(0), valid);
  auto const ones = thrust::make_transform_iterator(thrust::counting_iterator<std::int64_t>(0),
                                                    d::ValidCount{valid});

  rmm::device_uvector<T> compact(static_cast<std::size_t>(members), stream, mr);
  rmm::device_uvector<std::int64_t> selected(1, stream, mr);
  d::with_temporary(
      [&](void* storage, std::size_t& bytes) {
        return cub::DeviceSelect::Flagged(storage, bytes, values, flags, compact.data(),
                                          selected.data(), members, stream.value());
      },
      "select valid bag members", stream, mr);

  rmm::device_uvector<std::int64_t> counts(static_cast<std::size_t>(bags), stream, mr);
  d::with_temporary(
      [&](void* storage, std::size_t& bytes) {
        return cub::DeviceSegmentedReduce::Sum(storage, bytes, ones, counts.data(), bags, offsets,
                                               offsets + 1, stream.value());
      },
      "count valid bag members", stream, mr);

  SortedBags<T> sorted{rmm::device_uvector<T>(static_cast<std::size_t>(members), stream, mr),
                       rmm::device_uvector<std::int64_t>(static_cast<std::size_t>(bags) + 1,
                                                         stream, mr),
                       rmm::device_uvector<std::int64_t>(static_cast<std::size_t>(bags), stream, mr)};
  require_cuda(cudaMemsetAsync(sorted.offsets.data(), 0, sizeof(std::int64_t), stream.value()),
               "bag offsets");
  d::with_temporary(
      [&](void* storage, std::size_t& bytes) {
        return cub::DeviceScan::InclusiveSum(storage, bytes, counts.data(),
                                             sorted.offsets.data() + 1, bags, stream.value());
      },
      "scan valid bag members", stream, mr);
  thrust::transform(rmm::exec_policy_nosync(stream, mr), thrust::counting_iterator<std::int64_t>(0),
                    thrust::counting_iterator<std::int64_t>(bags), sorted.nulls.begin(),
                    d::BagNulls{offsets, counts.data()});
  d::with_temporary(
      [&](void* storage, std::size_t& bytes) {
        return cub::DeviceSegmentedSort::SortKeys(storage, bytes, compact.data(), sorted.keys.data(),
                                                  members, bags, sorted.offsets.data(),
                                                  sorted.offsets.data() + 1, stream.value());
      },
      "sort bag members", stream, mr);
  return sorted;
}

// For each pair p, the members of bag bags[p] that satisfy
// `left[p] comparison member` (left validity `left_mask` from bit
// `left_offset`).
template <typename T>
rmm::device_uvector<std::int64_t> count_bag_comparisons(
    SortedBags<T> const& sorted, std::int64_t const* bags, T const* left,
    std::uint32_t const* left_mask, std::int64_t left_offset, std::int64_t pairs,
    BagComparison comparison, rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) {
  rmm::device_uvector<std::int64_t> counts(static_cast<std::size_t>(pairs), stream, mr);
  BagComparisonCount<T> const count{sorted.keys.data(), sorted.offsets.data(), sorted.nulls.data(),
                                    comparison};
  thrust::transform(rmm::exec_policy_nosync(stream, mr), thrust::counting_iterator<std::int64_t>(0),
                    thrust::counting_iterator<std::int64_t>(pairs), counts.begin(),
                    bag_comparison_detail::PairCount<T>{count, bags, left,
                                                        RowValid{left_mask, left_offset}});
  return counts;
}

}
